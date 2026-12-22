// The element-wise kernels of one RWKV-7 block in inference (block_op.cpp), on bf16 tensors of BT = B * T rows.
//
//   mix        out_k = x + (x[t - 1] - x) * p_k for K mixing vectors; `prev` stands before the first token
//   act        y = tanh(y), z = sigmoid(z)
//   pre        from the matrix products to the WKV kernel's inputs, in place:
//                w_pre = w0 + w (+ offset * scale at an adapter's rows);   w = -softplus(-w_pre) - 0.5
//                a_pre = a0 + a (+ offset * scale at an adapter's rows);   lr = sigmoid(a_pre)
//                v = v + (v_first - v) * sigmoid(v0 + z)                   (without v0: v stays)
//                kk = normalize(k * k_k) per head;  z = -kk;  a = kk * lr;  k = k * (1 + (lr - 1) * k_a)
//   post       xg = (y + sum_head(r * k * r_k) * v) * g
//   relu2      h = relu(h) ** 2
//   add        y = x + y, and the last token of `last` into the state
//   take_rows  out[k][i] = x_k[rows[i]];   add_rows  y_k[rows[i]] += d[k][i]      (rows with a low-rank adapter)
//
// Numerics: every op of the eager code (model.py) is evaluated as PyTorch evaluates it, in fp32 and rounded to bf16
// (nearest even) after each op. The two sums over the 64 channels of a head (the norm of k, the bonus) are accumulated in
// fp32 in the order of PyTorch's reduction, a binary tree over the channels; `order` selects the tree of this PyTorch
// (fused_block.py finds it). No fast-math (see _elementwise_cflags in wkv_loader.py).
//
// A thread reads all it needs of an element before it writes, and no other thread touches that element: outputs may
// overwrite inputs.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <stdint.h>
#include <vector>

#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_bf16.h>
#endif

namespace RWKV_OP_NS {   // several builds can share a process

using at::Tensor;
using List = std::vector<Tensor>;

namespace {

constexpr int MAX_MIXED = 6, MAX_ADAPTERS = 4;
constexpr int THREADS = 256;
constexpr int N = 64;                 // head size
constexpr int HEADS = THREADS / N;    // heads per block, one channel per thread
constexpr int ROWS = 8;               // rows per block

__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }

// fp32 -> bf16 bits, round to nearest even (NaN -> canonical NaN), as c10::BFloat16(float).
__device__ __forceinline__ uint32_t f2bf(float f) {
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
#else
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
#endif
}

__device__ __forceinline__ float rnd(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ float ld(const uint16_t* p) { return bf2f(*p); }
__device__ __forceinline__ void st(uint16_t* p, float f) { *p = static_cast<uint16_t>(f2bf(f)); }
__device__ __forceinline__ float sigmoid(float a) { return rnd(1.f / (1.f + expf(-a))); }

template <int V>
struct alignas(2 * V) Pack {
    uint16_t h[V];
};
template <int V>
__device__ __forceinline__ Pack<V> ldv(const uint16_t* p) { return *reinterpret_cast<const Pack<V>*>(p); }
template <int V>
__device__ __forceinline__ void stv(uint16_t* p, const Pack<V>& v) { *reinterpret_cast<Pack<V>*>(p) = v; }
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)

// Thread i of the launch handles V channels, from c, of row `row`.
template <int V>
struct Place {
    int64_t row, c;
    bool active;
    __device__ __forceinline__ Place(int64_t n_rows, int64_t C) {
        const int64_t i = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x, groups = C / V;
        active = i < n_rows * groups;
        row = i / groups;
        c = (i - row * groups) * V;
    }
};

struct Srcs { const uint16_t* p[MAX_MIXED]; };
struct Dsts { uint16_t* p[MAX_MIXED]; };

// ---------------------------------------------------------------------------------------------------------------
// prev: [B, C] in bf16 or fp32, null: zeros. keep: x goes there (T = 1: the token before the next call's).
template <int V>
__global__ void __launch_bounds__(THREADS) mix_kernel(
    const uint16_t* x, const uint16_t* prev, const float* prev32, Srcs p, Dsts out, uint16_t* keep, int K, int64_t BT,
    int64_t T, int64_t C) {
    const Place<V> at(BT, C);
    if (!at.active) return;
    const int64_t idx = at.row * C + at.c, b = at.row / T;
    const Pack<V> xn = ldv<V>(x + idx);
    Pack<V> xp;
    if (at.row != b * T) {
        xp = ldv<V>(x + idx - C);
    } else if (prev != nullptr) {
        xp = ldv<V>(prev + b * C + at.c);
    } else {
        EACH(j, V) xp.h[j] = prev32 != nullptr ? static_cast<uint16_t>(f2bf(prev32[b * C + at.c + j])) : 0;
    }
    float xf[V], xx[V];
    EACH(j, V) {
        xf[j] = bf2f(xn.h[j]);
        xx[j] = rnd(bf2f(xp.h[j]) - xf[j]);
    }
    for (int k = 0; k < K; k++) {
        const Pack<V> pk = ldv<V>(p.p[k] + at.c);
        Pack<V> o;
        EACH(j, V) o.h[j] = static_cast<uint16_t>(f2bf(xf[j] + rnd(xx[j] * bf2f(pk.h[j]))));
        stv<V>(out.p[k] + idx, o);
    }
    if (keep != nullptr) stv<V>(keep + b * C + at.c, xn);
}

template <int V>
__global__ void __launch_bounds__(THREADS) act_kernel(uint16_t* y, uint16_t* z, int64_t n_y, int64_t n_z) {
    int64_t i = (static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x) * V;
    if (i < n_y) {
        Pack<V> v = ldv<V>(y + i);
        EACH(j, V) v.h[j] = static_cast<uint16_t>(f2bf(tanhf(bf2f(v.h[j]))));
        stv<V>(y + i, v);
        return;
    }
    i -= n_y;
    if (i >= n_z) return;
    Pack<V> v = ldv<V>(z + i);
    EACH(j, V) v.h[j] = static_cast<uint16_t>(f2bf(1.f / (1.f + expf(-bf2f(v.h[j])))));
    stv<V>(z + i, v);
}

template <int V>
__global__ void __launch_bounds__(THREADS) relu2_kernel(uint16_t* h, int64_t n) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x) * V;
    if (i >= n) return;
    Pack<V> v = ldv<V>(h + i);
    EACH(j, V) {
        const float f = bf2f(v.h[j]), r = f <= 0.f ? 0.f : f;   // NaN stays
        v.h[j] = static_cast<uint16_t>(f2bf(r * r));
    }
    stv<V>(h + i, v);
}

// state, state32: [B, C] in bf16 or fp32, or both null.
template <int V>
__global__ void __launch_bounds__(THREADS) add_kernel(
    const uint16_t* x, uint16_t* y, const uint16_t* last, uint16_t* state, float* state32, int64_t BT, int64_t T, int64_t C) {
    const Place<V> at(BT, C);
    if (!at.active) return;
    const int64_t idx = at.row * C + at.c, b = at.row / T;
    const Pack<V> xv = ldv<V>(x + idx);
    Pack<V> v = ldv<V>(y + idx);
    EACH(j, V) v.h[j] = static_cast<uint16_t>(f2bf(bf2f(xv.h[j]) + bf2f(v.h[j])));
    stv<V>(y + idx, v);
    if (at.row != b * T + T - 1 || (state == nullptr && state32 == nullptr)) return;
    const Pack<V> l = ldv<V>(last + idx);
    if (state != nullptr) {
        stv<V>(state + b * C + at.c, l);
    } else {
        EACH(j, V) state32[b * C + at.c + j] = bf2f(l.h[j]);
    }
}

template <int V>
__global__ void __launch_bounds__(THREADS) take_rows_kernel(
    Srcs x, const int64_t* rows, uint16_t* out, int K, int64_t n, int64_t C) {
    const Place<V> at(n, C);
    if (!at.active) return;
    const int64_t idx = rows[at.row] * C + at.c;
    for (int k = 0; k < K; k++) stv<V>(out + (k * n + at.row) * C + at.c, ldv<V>(x.p[k] + idx));
}

template <int V>
__global__ void __launch_bounds__(THREADS) add_rows_kernel(
    Dsts y, const int64_t* rows, const uint16_t* d, int K, int64_t n, int64_t C) {
    const Place<V> at(n, C);
    if (!at.active) return;
    const int64_t idx = rows[at.row] * C + at.c;
    for (int k = 0; k < K; k++) {
        Pack<V> v = ldv<V>(y.p[k] + idx);
        const Pack<V> dv = ldv<V>(d + (k * n + at.row) * C + at.c);
        EACH(j, V) v.h[j] = static_cast<uint16_t>(f2bf(bf2f(v.h[j]) + bf2f(dv.h[j])));
        stv<V>(y.p[k] + idx, v);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// sums over the channels of a head
// ---------------------------------------------------------------------------------------------------------------
// Leaf of the binary tree (adjacent leaves are added first) that channel i of a head is.
//   0: pairs at distance 32, 16, 8, 4, 2, 1      CUDA, PyTorch with decreasing shuffle offsets
//   1: distance 32, then 1, 2, 4, 8, 16          CUDA, PyTorch with increasing shuffle offsets
//   2: distance 1, 2, 4, 8, 16, 32               64-lane subgroups (ROCm)
template <int ORDER>
__device__ __forceinline__ int leaf(int i) {
    if (ORDER == 0) return ((i & 1) << 5) | ((i & 2) << 3) | ((i & 4) << 1) | ((i & 8) >> 1) | ((i & 16) >> 3) | (i >> 5);
    if (ORDER == 1) return ((i & 31) << 1) | (i >> 5);
    return i;
}

__device__ __forceinline__ float tree8(const float* p) {
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// Sum of x over the 64 threads of a head, returned to all of them. `leaves` and `part` are the head's own shared
// memory; two calls in a row need nothing in between.
template <int ORDER>
__device__ __forceinline__ float head_sum(float x, int i, float* leaves, float* part) {
    leaves[leaf<ORDER>(i)] = 0.f + x;
    __syncthreads();
    if ((i & 7) == 0) part[i >> 3] = tree8(leaves + i);
    __syncthreads();
    return tree8(part);
}

struct Head {   // what thread, head and channel a thread works on
    int i, slot, h, c;
    bool active;
    __device__ __forceinline__ Head(int H) {
        i = threadIdx.x % N;
        slot = threadIdx.x / N;
        h = blockIdx.x * HEADS + slot;
        c = h * N + i;
        active = h < H;
    }
};

#define FOR_ROWS(bt, BT) \
    for (int64_t bt = static_cast<int64_t>(blockIdx.y) * ROWS, bt##_end = bt + ROWS < (BT) ? bt + ROWS : (BT); bt < bt##_end; bt++)

struct PreArgs {
    const uint16_t *w0, *a0, *v0, *k_k, *k_a, *v_first;
    uint16_t *k, *v, *w, *a, *z;
    // Adapter j works on the rows whose number is in [start[j], end[j]): the row itself, or slot[row] if there is a slot.
    const uint16_t *off_w[MAX_ADAPTERS], *off_a[MAX_ADAPTERS];
    float scale[MAX_ADAPTERS];
    int64_t start[MAX_ADAPTERS], end[MAX_ADAPTERS];
    const int32_t* slot;
    int J;
};

template <int ORDER>
__global__ void __launch_bounds__(THREADS) pre_kernel(PreArgs p, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Head at(H);
    const int c = at.c;
    const bool gate = p.v0 != nullptr;
    float k_k = 0.f, k_a = 0.f, w0 = 0.f, a0 = 0.f, v0 = 0.f, off_w[MAX_ADAPTERS], off_a[MAX_ADAPTERS];
    if (at.active) {
        k_k = ld(p.k_k + c); k_a = ld(p.k_a + c); w0 = ld(p.w0 + c); a0 = ld(p.a0 + c);
        if (gate) v0 = ld(p.v0 + c);
        for (int j = 0; j < p.J; j++) {
            off_w[j] = rnd(ld(p.off_w[j] + c) * p.scale[j]);
            off_a[j] = rnd(ld(p.off_a[j] + c) * p.scale[j]);
        }
    }
    const float eps = rnd(1e-12f);
    FOR_ROWS(bt, BT) {
        const int64_t i = bt * H * N + c;
        const float k = at.active ? ld(p.k + i) : 0.f;
        const float kk0 = rnd(k * k_k);
        const float n = rnd(sqrtf(head_sum<ORDER>(kk0 * kk0, at.i, leaves[at.slot], part[at.slot])));
        if (!at.active) continue;
        float w_pre = rnd(w0 + ld(p.w + i)), a_pre = rnd(a0 + ld(p.a + i));
        if (p.J > 0) {   // the adapter that works on this row, if any
            const int64_t s = p.slot != nullptr ? p.slot[bt] : bt;
            for (int j = 0; j < p.J; j++) {
                if (s < p.start[j] || s >= p.end[j]) continue;
                w_pre = rnd(w_pre + off_w[j]);
                a_pre = rnd(a_pre + off_a[j]);
            }
        }
        const float kk = rnd(kk0 / (n < eps ? eps : n)), a = sigmoid(a_pre), m = -w_pre;
        st(p.w + i, -rnd(m > 20.f ? m : log1pf(expf(m))) - 0.5f);
        st(p.a + i, kk * a);
        if (gate) {
            const float v = ld(p.v + i), s_v = sigmoid(rnd(v0 + ld(p.z + i)));
            st(p.v + i, v + rnd(rnd(ld(p.v_first + i) - v) * s_v));
        }
        st(p.z + i, -kk);
        st(p.k + i, k * rnd(1.f + rnd(rnd(a - 1.f) * k_a)));
    }
}

template <int ORDER>
__global__ void __launch_bounds__(THREADS) post_kernel(
    uint16_t* y, const uint16_t* r, const uint16_t* k, const uint16_t* v, const uint16_t* g, const uint16_t* r_k, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Head at(H);
    const float rk = at.active ? ld(r_k + at.c) : 0.f;
    FOR_ROWS(bt, BT) {
        const int64_t i = bt * H * N + at.c;
        const float x = at.active ? rnd(rnd(ld(r + i) * ld(k + i)) * rk) : 0.f;
        const float bonus = rnd(head_sum<ORDER>(x, at.i, leaves[at.slot], part[at.slot]));
        if (at.active) st(y + i, rnd(ld(y + i) + rnd(bonus * ld(v + i))) * ld(g + i));
    }
}

// sum = sum_head(x), norm = norm_head(x): to find the reduction order
template <int ORDER>
__global__ void __launch_bounds__(THREADS) head_sum_kernel(const uint16_t* x, uint16_t* sum, uint16_t* norm, int64_t BT, int H) {
    __shared__ float leaves[HEADS][N], part[HEADS][8];
    const Head at(H);
    FOR_ROWS(bt, BT) {
        const float v = at.active ? ld(x + bt * H * N + at.c) : 0.f;
        const float s = head_sum<ORDER>(v, at.i, leaves[at.slot], part[at.slot]);
        const float s2 = head_sum<ORDER>(v * v, at.i, leaves[at.slot], part[at.slot]);
        if (!at.active || at.i != 0) continue;
        st(sum + bt * H + at.h, s);
        st(norm + bt * H + at.h, sqrtf(s2));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------
const uint16_t* cptr(const Tensor& t) { return t.defined() ? reinterpret_cast<const uint16_t*>(t.data_ptr()) : nullptr; }
uint16_t* mptr(const Tensor& t) { return t.defined() ? reinterpret_cast<uint16_t*>(t.data_ptr()) : nullptr; }
float* fptr(const Tensor& t) { return t.defined() ? reinterpret_cast<float*>(t.data_ptr()) : nullptr; }
bool is_bf16(const Tensor& t) { return t.defined() && t.scalar_type() == at::kBFloat16; }

Srcs srcs(const List& t) {
    Srcs s{};
    for (size_t k = 0; k < t.size(); k++) s.p[k] = cptr(t[k]);
    return s;
}
Dsts dsts(const List& t) {
    Dsts s{};
    for (size_t k = 0; k < t.size(); k++) s.p[k] = mptr(t[k]);
    return s;
}

// 8 channels per thread where the size and every pointer allow 16-byte loads, else 1.
bool wide(int64_t n, std::initializer_list<Tensor> one, const List& more = {}) {
    const auto ok = [](const Tensor& t) { return !t.defined() || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; };
    if (n % 8 != 0) return false;
    for (const Tensor& t : one)
        if (!ok(t)) return false;
    for (const Tensor& t : more)
        if (!ok(t)) return false;
    return true;
}

// `n` values, V per thread
#define LAUNCH(kernel, is_wide, n, ...)                                                                                  \
    do {                                                                                                                 \
        const int64_t groups_ = (n) / ((is_wide) ? 8 : 1);                                                               \
        if (groups_ > 0) {                                                                                               \
            const unsigned int blocks_ = static_cast<unsigned int>((groups_ + THREADS - 1) / THREADS);                   \
            cudaStream_t stream_ = at::cuda::getCurrentCUDAStream();                                                     \
            if (is_wide) kernel<8><<<blocks_, THREADS, 0, stream_>>>(__VA_ARGS__);                                       \
            else kernel<1><<<blocks_, THREADS, 0, stream_>>>(__VA_ARGS__);                                               \
            C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                              \
        }                                                                                                                \
    } while (0)

#define LAUNCH_HEADS(kernel, order, BT, H, ...)                                                                          \
    do {                                                                                                                 \
        const dim3 grid_(((H) + HEADS - 1) / HEADS, static_cast<unsigned int>(((BT) + ROWS - 1) / ROWS));                \
        cudaStream_t stream_ = at::cuda::getCurrentCUDAStream();                                                         \
        if ((order) == 0) kernel<0><<<grid_, THREADS, 0, stream_>>>(__VA_ARGS__);                                        \
        else if ((order) == 1) kernel<1><<<grid_, THREADS, 0, stream_>>>(__VA_ARGS__);                                   \
        else kernel<2><<<grid_, THREADS, 0, stream_>>>(__VA_ARGS__);                                                     \
        C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                                  \
    } while (0)

} // namespace

List block_mix(const Tensor& x, const Tensor& prev, const List& p, int64_t T, const Tensor& keep) {
    const int64_t BT = x.size(0), C = x.size(1);
    List out;
    for (size_t k = 0; k < p.size(); k++) out.push_back(at::empty_like(x));
    List all(p);
    all.insert(all.end(), out.begin(), out.end());
    const bool w = wide(C, {x, prev, keep}, all), half = is_bf16(prev);
    LAUNCH(mix_kernel, w, BT * C, cptr(x), half ? cptr(prev) : nullptr, half ? nullptr : fptr(prev), srcs(p), dsts(out), mptr(keep),
           static_cast<int>(p.size()), BT, T, C);
    return out;
}

void block_act(const Tensor& y, const Tensor& z) {
    const bool w = wide(y.numel(), {y, z}) && z.numel() % 8 == 0;
    LAUNCH(act_kernel, w, y.numel() + z.numel(), mptr(y), mptr(z), y.numel(), z.numel());
}

void block_relu2(const Tensor& h) {
    LAUNCH(relu2_kernel, wide(h.numel(), {h}), h.numel(), mptr(h), h.numel());
}

void block_add(const Tensor& x, const Tensor& y, const Tensor& last, const Tensor& state, int64_t T) {
    const int64_t BT = y.size(0), C = y.size(1);
    const bool half = is_bf16(state);
    LAUNCH(add_kernel, wide(C, {x, y, last, state}), BT * C, cptr(x), mptr(y), cptr(last), half ? mptr(state) : nullptr,
           half ? nullptr : fptr(state), BT, T, C);
}

Tensor block_take_rows(const List& x, const Tensor& rows) {
    const int64_t n = rows.numel(), C = x[0].size(1);
    const int K = static_cast<int>(x.size());
    Tensor out = at::empty({K, n, C}, x[0].options());
    LAUNCH(take_rows_kernel, wide(C, {out}, x), n * C, srcs(x), rows.data_ptr<int64_t>(), mptr(out), K, n, C);
    return out;
}

void block_add_rows(const List& y, const Tensor& rows, const Tensor& d) {
    const int64_t n = rows.numel(), C = y[0].size(1);
    LAUNCH(add_rows_kernel, wide(C, {d}, y), n * C, dsts(y), rows.data_ptr<int64_t>(), cptr(d), static_cast<int>(y.size()), n, C);
}

// t: w0, a0, v0, k_k, k_a, v_first, then k, v, w, a, z; off: the offsets of w and a of each adapter
void block_pre(const List& t, const List& off, at::ArrayRef<double> scale, at::IntArrayRef start, at::IntArrayRef end,
               const Tensor& slot, int64_t order) {
    PreArgs p{};
    p.w0 = cptr(t[0]); p.a0 = cptr(t[1]); p.v0 = cptr(t[2]); p.k_k = cptr(t[3]); p.k_a = cptr(t[4]); p.v_first = cptr(t[5]);
    p.k = mptr(t[6]); p.v = mptr(t[7]); p.w = mptr(t[8]); p.a = mptr(t[9]); p.z = mptr(t[10]);
    p.J = static_cast<int>(scale.size());
    TORCH_CHECK(p.J <= MAX_ADAPTERS, "at most ", MAX_ADAPTERS, " adapters");
    for (int j = 0; j < p.J; j++) {
        p.off_w[j] = cptr(off[2 * j]); p.off_a[j] = cptr(off[2 * j + 1]);
        p.scale[j] = static_cast<float>(scale[j]);
        p.start[j] = start[j]; p.end[j] = end[j];
    }
    p.slot = slot.defined() ? slot.data_ptr<int32_t>() : nullptr;
    const int64_t BT = t[6].size(0);
    const int H = static_cast<int>(t[6].size(1) / N);
    LAUNCH_HEADS(pre_kernel, order, BT, H, p, BT, H);
}

void block_post(const Tensor& y, const Tensor& r, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& r_k, int64_t order) {
    const int64_t BT = y.size(0);
    const int H = static_cast<int>(y.size(1) / N);
    LAUNCH_HEADS(post_kernel, order, BT, H, mptr(y), cptr(r), cptr(k), cptr(v), cptr(g), cptr(r_k), BT, H);
}

List block_head_sum(const Tensor& x, int64_t order) {
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    const int64_t BT = x.size(0);
    const int H = static_cast<int>(x.size(1) / N);
    List out{at::empty({BT, H}, x.options()), at::empty({BT, H}, x.options())};
    LAUNCH_HEADS(head_sum_kernel, order, BT, H, cptr(x), mptr(out[0]), mptr(out[1]), BT, H);
    return out;
}

} // namespace RWKV_OP_NS
