#include <cuda_bf16.h>
#include <assert.h>

// The RWKV-7 recurrence of one head. S is C x C, row i belongs to value channel i, column j to key channel j; per step
//   sa_i = sum_j a_j S_ij;   S_ij = S_ij w_j + sa_i b_j + v_i k_j;   y_i = sum_j S_ij q_j
// Its gradient walks the steps backwards and recovers S from the copies kept at the end of every chunk.
//   w q k v a b y: bf16 (B, T, H, C), the decay is exp(-exp(w));  sa: fp32 (B, T, H, C);  s: fp32 (B, H, chunks, C, C), s[j][i] = S_ij
//
// The same kernels as rwkvtune's. Two implementations with the same operations in the same order, on NVIDIA with the same bits
// (tests/test_wkv7_kernels.py):
//   plain      unusual head sizes, and the tests' reference (-DWKV7_PLAIN)
//   arranged   for NVIDIA, 1.1 to 2 times faster; for AMD (head size 64), forward 2 to 2.5 and backward 3.5 to 7.5 times faster
#if defined(WKV7_PLAIN) || _C_ > 64 || _C_ % 8 != 0 || (defined(__HIP_PLATFORM_AMD__) && _C_ != 64)
#define WKV7_USE_PLAIN
#elif defined(__HIP_PLATFORM_AMD__)
#define WKV7_FOR_AMD
#endif

using bf = __nv_bfloat16;
typedef bf * __restrict__ F_;
typedef const bf * __restrict__ In;

// Built once per package and head size with -DRWKV_OP_NS=<name> (see wkv_loader.py): everything below lives in
// that C++ namespace, so several builds can be loaded into one process without their symbols interposing.
#ifndef RWKV_OP_NS
#error "compile with -DRWKV_OP_NS=<namespace>"
#endif

namespace RWKV_OP_NS {

#ifdef WKV7_USE_PLAIN

__device__ inline float to_float(const bf & u) { return __bfloat162float(u); }
#if defined(__HIP_PLATFORM_AMD__)
// HIP's bf16 header has no __float2bfloat16_rn; __float2bfloat16 also rounds to nearest even.
__device__ inline bf to_bf(const float & u) { return __float2bfloat16(u); }
#else
__device__ inline bf to_bf(const float & u) { return __float2bfloat16_rn(u); }
#endif

// HIP: both kernels run with C threads per block. Without a bound the compiler budgets registers for 1024-thread
// blocks (192 VGPRs on RDNA3) and spills; with it a lane can use all 256. Register allocation only: bit-identical.
#if defined(__HIP_PLATFORM_AMD__)
#define WKV_BOUNDS __launch_bounds__(_C_)
#else
#define WKV_BOUNDS
#endif

// s_, sa_: what backward needs (40 KB per token at C = 2048); null: not written (nothing will be differentiated, or the
// caller runs this kernel again in backward).
__global__ void WKV_BOUNDS forward_kernel(int T, int H, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, bf* y_, float* s_, float* sa_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;

    float state[C] = {0};
    const bool keep = s_ != nullptr;
    __shared__ float q[C], k[C], w[C], a[C], b[C];

    for (int t = 0; t < T; t++) {
        int ind = bb*T*H*C + t*H*C + hh * C + i;
        __syncthreads();
        q[i] = to_float(q_[ind]);
        // Fix: w computation consistent with official code
        // Official code: w = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5
        // Here w_ is in exp(-exp(w)) form
        // Note: the w_ received here is already preprocessed, see caller for details
        w[i] = __expf(-__expf(to_float(w_[ind])));
        k[i] = to_float(k_[ind]);
        a[i] = to_float(a_[ind]);
        b[i] = to_float(b_[ind]);
        __syncthreads();

        float sa = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            sa += a[j] * state[j];
        }
        if (keep) sa_[ind] = sa;

        float v = to_float(v_[ind]);
        float y = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            float& s = state[j];
            s = s * w[j] + sa * b[j] + k[j] * v;
            y += s * q[j];
        }
        y_[ind] = to_bf(y);

        if (keep && (t+1)%_CHUNK_LEN_ == 0) {
            int base = (bb*H+hh)*(T/_CHUNK_LEN_)*C*C + (t/_CHUNK_LEN_)*C*C + i;
#pragma unroll
            for (int j = 0; j < C; j++) {
                s_[base + j*C] = state[j];
            }
        }
    }
}

__global__ void WKV_BOUNDS backward_kernel(int T, int H, F_ w_, F_ q_, F_ k_, F_ v_, F_ a_, F_ b_, F_ dy_, float * __restrict__ s_, float * __restrict__ sa_, bf* dw_, bf* dq_, bf* dk_, bf* dv_, bf* da_, bf* db_) {
    constexpr int C = _C_;
    int bb = blockIdx.y, hh = blockIdx.x, i = threadIdx.x;

    float stateT[C] = {0}, dstateT[C] = {0};
#if defined(__HIP_PLATFORM_AMD__)
    // AMD RDNA3 (2026-12-17): three C-float arrays per thread need more than the 256 VGPRs a lane can have, and the
    // overflow went to scratch memory (548 bytes/lane), which made this kernel ~25x slower than the forward pass.
    // dstate lives in LDS instead, one column per thread ([j][i]: consecutive threads hit consecutive banks). Same
    // operations in the same order, so the results are bit-identical; NVIDIA keeps the register version.
    __shared__ float dstate_s[C][C];
#define DSTATE(j) dstate_s[j][i]
#pragma unroll
    for (int j = 0; j < C; j++) DSTATE(j) = 0;
#else
    float dstate[C] = {0};
#define DSTATE(j) dstate[j]
#endif
    __shared__ float w[C], q[C], k[C], v[C], a[C], b[C], dy[C], sa[C], dSb_shared[C];
    float qi, wi, ki, ai, bi, dyi;

    for (int t = T-1; t >= 0; t--) {
        int ind = bb*T*H*C + t*H*C + hh * C + i;
        __syncthreads();
        q[i] = qi = to_float(q_[ind]);
        float wi_fac = -__expf(to_float(w_[ind]));
        w[i] = wi = __expf(wi_fac);
        k[i] = ki = to_float(k_[ind]);
        a[i] = ai = to_float(a_[ind]);
        b[i] = bi = to_float(b_[ind]);
        v[i] = to_float(v_[ind]);
        dy[i] = dyi = to_float(dy_[ind]);
        sa[i] = sa_[ind];
        __syncthreads();

        if ((t+1)%_CHUNK_LEN_ == 0) {
            int base = (bb*H+hh)*(T/_CHUNK_LEN_)*C*C + (t/_CHUNK_LEN_)*C*C + i*C;
#pragma unroll
            for (int j = 0; j < C; j++) {
                stateT[j] = s_[base + j];
            }
        }

        float dq = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            dq += stateT[j]*dy[j];
        }
        dq_[ind] = to_bf(dq);

        float iwi = 1.0f/wi;
#pragma unroll        
        for (int j = 0; j < C; j++) {
            stateT[j] = (stateT[j] - ki*v[j] - bi*sa[j]) * iwi;
            DSTATE(j) += dyi * q[j];
            dstateT[j] += qi * dy[j];
        }

        float dw = 0, dk = 0, dv = 0, db = 0, dSb = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            dw += dstateT[j]*stateT[j];
            dk += dstateT[j]*v[j];
            dv += DSTATE(j)*k[j];
            dSb += DSTATE(j)*b[j];
            db += dstateT[j]*sa[j];
        }
        dw_[ind] = to_bf(dw * wi * wi_fac);
        dk_[ind] = to_bf(dk);
        dv_[ind] = to_bf(dv);
        db_[ind] = to_bf(db);

        __syncthreads();
        dSb_shared[i] = dSb;
        __syncthreads();

        float da = 0;
#pragma unroll
        for (int j = 0; j < C; j++) {
            da += stateT[j]*dSb_shared[j];
        }
        da_[ind] = to_bf(da);

#pragma unroll        
        for (int j = 0; j < C; j++) {
            DSTATE(j) = DSTATE(j)*w[j] + dSb * a[j];
            dstateT[j] = dstateT[j]*wi + ai * dSb_shared[j];
        }
    }
}
#undef DSTATE

#else   // arranged for NVIDIA

// What costs time on these cards, and what is done about it:
//   - A barrier and the loads behind it cost some 100 cycles: threads meet once per GROUP steps, not once per step, and fetch from
//     global memory one group ahead.
//   - An SM serves one shared-memory load of a warp every two cycles, whatever its width up to 16 bytes: vectors are read four
//     channels at a time.
//   - The sums run over j one after the other (their order is part of the result), four cycles an addition: y and the next
//     step's sa are summed side by side, right behind the update of S.
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); i++)
constexpr int C = _C_, GROUP = 4;
static_assert(_CHUNK_LEN_ % GROUP == 0, "a chunk is a whole number of groups");

__device__ __forceinline__ float up(bf u) { return __bfloat162float(u); }
#ifdef WKV7_FOR_AMD
__device__ __forceinline__ bf down(float u) { return __float2bfloat16(u); }   // to nearest even as well
#else
__device__ __forceinline__ bf down(float u) { return __float2bfloat16_rn(u); }
#endif
__device__ __forceinline__ float pack(bf x, bf y) { return __uint_as_float(__bfloat16_as_ushort(x) | __bfloat16_as_ushort(y) << 16); }
__device__ __forceinline__ float low(float p) { return __uint_as_float(__float_as_uint(p) << 16); }
__device__ __forceinline__ float high(float p) { return __uint_as_float(__float_as_uint(p) & 0xffff0000u); }

struct Vec {   // a head's channels
    float4 x[C / 4];
    __device__ __forceinline__ float& operator[](int j) { return ((float*)x)[j]; }
    __device__ __forceinline__ float at(int j) const { return ((const float*)x)[j]; }
    __device__ __forceinline__ void get(int j, float* to) const { const float4 z = x[j / 4]; to[0] = z.x; to[1] = z.y; to[2] = z.z; to[3] = z.w; }
};

#ifdef WKV7_FOR_AMD

// What costs time on RDNA, and what is done about it:
//   - __syncthreads also waits for the stores to global memory and empties the cache of the compute unit. These threads share
//     nothing but shared memory: meet() orders that alone, and once per GROUP steps.
//   - Global memory answers after about as long as a step or two take: loads are made a group ahead.
//   - The compiler would make all the shared-memory loads of a step at once and spill what no longer fits in the registers: a
//     step goes through its channels a block at a time, one block of loads ahead of the sums.
__device__ __forceinline__ void meet() { __barrier(__CLK_LOCAL_MEM_FENCE); }
// x is ready here, and no load or store is moved across.
__device__ __forceinline__ void stay(float& x) { __asm__ volatile("" : "+v"(x) :: "memory"); }
// p, the same for all threads of a block, in scalar registers: or the compiler adds the thread's part to it first, once and for all,
// and every pointer takes two vector registers.
template <class F> __device__ __forceinline__ F* fixed(F* p) {
    auto q = (__attribute__((address_space(1))) F*)p;   // still known to be global memory: other loads take the slower way
    __asm__("" : "+s"(q)); return (F*)q;
}

// A thread holds a row of S. (Two rows, which take half as many shared-memory loads per head, gain nothing here.)
template <bool KEEP>
__global__ void __launch_bounds__(_C_) forward_kernel(const int T, const int H, In w_, In q_, In k_, In v_, In a_, In b_, F_ y_, float* __restrict__ s_, float* __restrict__ sa_) {
    constexpr int BLOCK = 8;
    __shared__ Vec W[2][GROUP], BK[2][GROUP], QA[2][GROUP], V[2][GROUP];   // two bf16 in a word: b and k, q and the next step's a
    const int step = H * C; const unsigned i = threadIdx.x;
    const long base = ((long)blockIdx.y * T * H + blockIdx.x) * C;
    bf w[GROUP], q[GROUP], k[GROUP], v[GROUP], a[GROUP], b[GROUP];
    auto fetch = [&](int t0) {
        EACH(g, GROUP) {
            const int t = min(t0 + g, T - 1); const long o = base + (long)t * step, next = base + (long)min(t + 1, T - 1) * step;
            w[g] = fixed(w_ + o)[i]; q[g] = fixed(q_ + o)[i]; k[g] = fixed(k_ + o)[i]; v[g] = fixed(v_ + o)[i]; b[g] = fixed(b_ + o)[i]; a[g] = fixed(a_ + next)[i];
        }
    };
    auto publish = [&](int slot) {
        EACH(g, GROUP) {
            W[slot][g][i] = __expf(-__expf(up(w[g]))); V[slot][g][i] = up(v[g]); BK[slot][g][i] = pack(b[g], k[g]); QA[slot][g][i] = pack(q[g], a[g]);
        }
    };
    float s[C], sa = 0;
    EACH(j, C) s[j] = 0;
    fetch(0); publish(0); fetch(GROUP);
    for (int t0 = 0, slot = 0; t0 < T; t0 += GROUP, slot ^= 1) {
        meet();
        publish(slot ^ 1); stay(sa); fetch(t0 + 2 * GROUP);   // not both groups in registers at once
#pragma unroll 1
        for (int g = 0; g < GROUP; g++) {
            float wj[2][BLOCK], bk[2][BLOCK], qa[2][BLOCK], y = 0, sn = 0;   // sn: the next step's sa
            const float vi = V[slot][g][i];
            auto read = [&](int c) { EACH(f, BLOCK / 4) { const int j = 4 * f, at = c * BLOCK + j; W[slot][g].get(at, wj[c & 1] + j); BK[slot][g].get(at, bk[c & 1] + j); QA[slot][g].get(at, qa[c & 1] + j); } };
            read(0);
            EACH(c, C / BLOCK) {
                if (c + 1 < C / BLOCK) read(c + 1);
                stay(y); stay(sn);
                EACH(f, BLOCK) {
                    const int j = c * BLOCK + f;
                    const float ww = wj[c & 1][f], bb = low(bk[c & 1][f]), kk = high(bk[c & 1][f]), qq = low(qa[c & 1][f]), aa = high(qa[c & 1][f]);
                    s[j] = __fmaf_rn(vi, kk, __fmaf_rn(s[j], ww, sa * bb));
                    y = __fmaf_rn(s[j], qq, y); sn = __fmaf_rn(aa, s[j], sn);
                }
            }
            const long o = base + (long)(t0 + g) * step;
            (y_ + o)[i] = down(y); if (KEEP) (sa_ + o)[i] = sa;
            sa = sn;
        }
        if (KEEP && (t0 + GROUP) % _CHUNK_LEN_ == 0) {
            float* const to = s_ + (((long)blockIdx.y * H + blockIdx.x) * (T / _CHUNK_LEN_) + t0 / _CHUNK_LEN_) * C * C;
            EACH(j, C) (to + j * C)[i] = s[j];
        }
    }
}

// Threads 0 .. C-1 hold a row of D, the gradient of S, and give dv and g, the gradient of sa, which feeds back into D. Threads
// C .. 2C-1 hold a column of S and of D, and give the other gradients, which need every g of their step and feed nothing back.
// So the first run a group ahead of the second, and only they read the inputs. What a step does to D last (D w + g a) and what
// the one before it does first (D + dy q) are one pass over the channels.
__global__ void __launch_bounds__(2 * _C_) backward_kernel(const int T, const int H, In w_, In q_, In k_, In v_, In a_, In b_, In dy_, const float* __restrict__ s_, const float* __restrict__ sa_,
                                                           F_ dw_, F_ dq_, F_ dk_, F_ dv_, F_ da_, F_ db_) {
    constexpr int BLOCK = 4;
    struct Step { Vec w, lnw, qa, kb, dyv, sa, g; };   // lnw = -exp(w): the decay's logarithm; qa: q, and a of the step after it; kb, dyv: two bf16 in a word
    __shared__ Step steps[3][GROUP];   // one group being written, one read by the rows, one by the columns
    const bool columns = __builtin_amdgcn_readfirstlane(threadIdx.x >= C);   // the same for all threads of a wave: a plain branch
    const int step = H * C, R = T / GROUP; const unsigned i = threadIdx.x % C;
    const long last = (((long)(blockIdx.y + 1) * T - 1) * H + blockIdx.x) * C;   // the head in the last step, from where the steps count backwards
    float d[C], one[2][BLOCK], two[2][BLOCK], three[2][BLOCK];
    EACH(j, C) d[j] = 0;
    auto read = [&](int c, const Vec& x, const Vec& y, const Vec& z) { EACH(f, BLOCK / 4) { const int j = 4 * f, at = c * BLOCK + j; x.get(at, one[c & 1] + j); y.get(at, two[c & 1] + j); z.get(at, three[c & 1] + j); } };
    if (!columns) {
        bf x[GROUP][7], a_after = __ushort_as_bfloat16(0); float x_sa[GROUP], g_after = 0;   // after: of the step done just before
        auto fetch = [&](int r) {
            EACH(g, GROUP) {
                const long o = last - (long)min(r * GROUP + g, T - 1) * step;
                x[g][0] = fixed(w_ + o)[i]; x[g][1] = fixed(q_ + o)[i]; x[g][2] = fixed(k_ + o)[i]; x[g][3] = fixed(b_ + o)[i];
                x[g][4] = fixed(a_ + o)[i]; x[g][5] = fixed(dy_ + o)[i]; x[g][6] = fixed(v_ + o)[i]; x_sa[g] = fixed(sa_ + o)[i];
            }
        };
        auto publish = [&](int slot) {
            EACH(g, GROUP) {
                Step& z = steps[slot][g]; const float lnw = -__expf(up(x[g][0]));
                z.lnw[i] = lnw; z.w[i] = __expf(lnw); z.qa[i] = pack(x[g][1], a_after); z.kb[i] = pack(x[g][2], x[g][3]); z.dyv[i] = pack(x[g][5], x[g][6]); z.sa[i] = x_sa[g];
                a_after = x[g][4];
            }
        };
        steps[2][GROUP - 1].w[i] = 0;   // nothing comes after the last step
        fetch(0); publish(0); fetch(1);
        for (int r = 0, slot = 0; r < R; r++, slot = (slot + 1) % 3) {
            meet();
            publish((slot + 1) % 3); fetch(r + 2);
#pragma unroll 1
            for (int g = 0; g < GROUP; g++) {
                Step& z = steps[slot][g];
                const Vec& w = (g ? steps[slot][g - 1] : steps[(slot + 2) % 3][GROUP - 1]).w;
                const float dyi = low(z.dyv[i]);
                float dv = 0, dsa = 0;
                read(0, w, z.qa, z.kb);
                EACH(c, C / BLOCK) {
                    if (c + 1 < C / BLOCK) read(c + 1, w, z.qa, z.kb);
                    stay(dv); stay(dsa);
                    EACH(f, BLOCK) {
                        const int j = c * BLOCK + f; const float qa = two[c & 1][f], kb = three[c & 1][f];
                        d[j] = __fmaf_rn(dyi, low(qa), __fmaf_rn(d[j], one[c & 1][f], g_after * high(qa)));
                        dv = __fmaf_rn(d[j], low(kb), dv); dsa = __fmaf_rn(d[j], high(kb), dsa);
                    }
                }
                z.g[i] = g_after = dsa;
                (dv_ + last - (long)(r * GROUP + g) * step)[i] = down(dv);
            }
        }
        meet();
    } else {
        const float4* const ends = (const float4*)(s_ + ((long)blockIdx.y * H + blockIdx.x) * (T / _CHUNK_LEN_) * C * C);
        int chunk = T / _CHUNK_LEN_;
        float s[C];
        EACH(j, C) s[j] = 0;
        meet();
        for (int r = 0, slot = 0; r < R; r++, slot = (slot + 1) % 3) {
            meet();
            if ((T - r * GROUP) % _CHUNK_LEN_ == 0) {   // a wait for global memory once in a chunk: there are no registers to load it ahead
                const float4* const from = ends + (long)--chunk * C * (C / 4);
                EACH(f, C / 4) { const float4 z = (from + f)[i * (C / 4)]; s[4 * f] = z.x; s[4 * f + 1] = z.y; s[4 * f + 2] = z.z; s[4 * f + 3] = z.w; }
            }
#pragma unroll 1
            for (int g = 0; g < GROUP; g++) {
                const Step& z = steps[slot][g];
                const float wi = z.w.at(i), iw = 1.0f / wi, lnw = z.lnw.at(i), qi = low(z.qa.at(i)), ki = low(z.kb.at(i)), bi = high(z.kb.at(i));
                const float ai = high((g + 1 < GROUP ? steps[slot][g + 1] : steps[(slot + 1) % 3][0]).qa.at(i));
                float dq = 0, dw = 0, dk = 0, db = 0, da = 0;
                read(0, z.dyv, z.sa, z.g);
                EACH(c, C / BLOCK) {
                    if (c + 1 < C / BLOCK) read(c + 1, z.dyv, z.sa, z.g);
                    stay(dq); stay(dw); stay(dk); stay(db); stay(da);
                    if (c) EACH(f, BLOCK) stay(d[(c - 1) * BLOCK + f]);
                    EACH(f, BLOCK) {
                        const int j = c * BLOCK + f; const float dy = low(one[c & 1][f]), v = high(one[c & 1][f]), sa = two[c & 1][f], dsa = three[c & 1][f];
                        dq = __fmaf_rn(s[j], dy, dq);
                        s[j] = iw * __fmaf_rn(-bi, sa, __fmaf_rn(-ki, v, s[j]));
                        const float e = __fmaf_rn(qi, dy, d[j]);
                        dw = __fmaf_rn(e, s[j], dw); dk = __fmaf_rn(e, v, dk); db = __fmaf_rn(e, sa, db); da = __fmaf_rn(s[j], dsa, da);
                        d[j] = __fmaf_rn(wi, e, ai * dsa);
                    }
                }
                const long o = last - (long)(r * GROUP + g) * step;
                (dq_ + o)[i] = down(dq); (dw_ + o)[i] = down(dw * wi * lnw); (dk_ + o)[i] = down(dk); (db_ + o)[i] = down(db); (da_ + o)[i] = down(da);
            }
        }
    }
}

void launch_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*a, bf*b, bf*y, float*s, float*sa, cudaStream_t stream) {
    const dim3 heads(H, B), threads(C);
    if (s) { forward_kernel<true><<<heads, threads, 0, stream>>>(T,H,w,q,k,v,a,b,y,s,sa); }
    else { forward_kernel<false><<<heads, threads, 0, stream>>>(T,H,w,q,k,v,a,b,y,s,sa); }
}

#else   // for NVIDIA

// A thread holds ROWS rows of S, or one of SEG segments of a row; then a row's sums pass from thread to thread by shuffles.
//   1 row, 2 segments   fewest cycles for a head that has an SM to itself
//   1 row, 1 segment    two heads per SM
//   2 rows, 1 segment   fewest shared-memory loads per head, for more
// s_, sa_: what backward needs (40 KB per token at 32 heads); KEEP = false: not written (nothing will be differentiated, or the
// caller runs this kernel again in backward).
template <int ROWS, int SEG, bool KEEP>
__global__ void forward_kernel(const int T, const int H, In w_, In q_, In k_, In v_, In a_, In b_, F_ y_, float* __restrict__ s_, float* __restrict__ sa_) {
    constexpr int N = C / ROWS, J = C / SEG, THREADS = N * SEG, WORDS = GROUP * C / THREADS;
    constexpr bool PACK = SEG > 1, AHEAD = SEG > 1;   // b and k in one word; read a step's vectors during the previous hand-over
    __shared__ Vec W[2][GROUP], B[2][GROUP], K[PACK ? 1 : 2][GROUP], QA[2][GROUP], V[2][GROUP];
    const int n = threadIdx.x, row = n / SEG, seg = n % SEG, step = H * C;
    const int part = THREADS > C ? n / C : 0, chan = THREADS > C ? n % C : n;   // the m-th word this thread loads: step part + m * THREADS / C, channel chan + m * THREADS % C
    const long base = ((long)blockIdx.y * T * H + blockIdx.x) * C;
    bf w[WORDS], q[WORDS], k[WORDS], v[WORDS], a[WORDS], b[WORDS];
    auto fetch = [&](int t0) {
        EACH(m, WORDS) {
            const int t = min(t0 + part + m * THREADS / C, T - 1), j = chan + m * THREADS % C;
            const long o = base + (long)t * step + j, next = base + (long)min(t + 1, T - 1) * step + j;
            w[m] = w_[o]; q[m] = q_[o]; k[m] = k_[o]; v[m] = v_[o]; b[m] = b_[o]; a[m] = a_[next];
        }
    };
    auto publish = [&](int slot) {
        EACH(m, WORDS) {
            const int g = part + m * THREADS / C, j = chan + m * THREADS % C;
            W[slot][g][j] = __expf(-__expf(up(w[m]))); V[slot][g][j] = up(v[m]); QA[slot][g][j] = pack(q[m], a[m]);
            if (PACK) B[slot][g][j] = pack(b[m], k[m]); else { B[slot][g][j] = up(b[m]); K[slot][g][j] = up(k[m]); }
        }
    };
    float s[J][ROWS], sa[ROWS];
    EACH(r, ROWS) { sa[r] = 0; EACH(j, J) s[j][r] = 0; }
    fetch(0); publish(0); fetch(GROUP);
    for (int t0 = 0, slot = 0; t0 < T; t0 += GROUP, slot ^= 1) {
        __syncthreads();
        publish(slot ^ 1); fetch(t0 + 2 * GROUP);
        float wj[J], bj[J], kj[J], qa[J], vi[ROWS];
        auto read = [&](int g) {
            EACH(r, ROWS) vi[r] = V[slot][g][row + r * N];
            EACH(f, J / 4) {
                const int j = 4 * f, c = seg * J + j;
                W[slot][g].get(c, wj + j); B[slot][g].get(c, bj + j); QA[slot][g].get(c, qa + j); if (!PACK) K[slot][g].get(c, kj + j);
            }
        };
        if (AHEAD) read(0);
        EACH(g, GROUP) {
            if (!AHEAD) read(g);
            float qj[J], aj[J], y[ROWS], sn[ROWS];   // sn: the next step's sa
            EACH(r, ROWS) y[r] = sn[r] = 0;
            EACH(j, J) {
                const float bb = PACK ? low(bj[j]) : bj[j], kk = PACK ? high(bj[j]) : kj[j];
                qj[j] = low(qa[j]); aj[j] = high(qa[j]);
                EACH(r, ROWS) {
                    s[j][r] = __fmaf_rn(vi[r], kk, __fmaf_rn(s[j][r], wj[j], sa[r] * bb));
                    y[r] = __fmaf_rn(s[j][r], qj[j], y[r]); sn[r] = __fmaf_rn(aj[j], s[j][r], sn[r]);
                }
            }
            if (AHEAD && g + 1 < GROUP) read(g + 1);
            EACH(p, SEG - 1) {   // the last segment ends up with the first one's sum carried on through all segments
                EACH(r, ROWS) { y[r] = __shfl_up_sync(~0u, y[r], 1); sn[r] = __shfl_up_sync(~0u, sn[r], 1); }
                EACH(j, J) EACH(r, ROWS) { y[r] = __fmaf_rn(s[j][r], qj[j], y[r]); sn[r] = __fmaf_rn(aj[j], s[j][r], sn[r]); }
            }
            const long o = base + (long)(t0 + g) * step + row;
            EACH(r, ROWS) {
                if (seg == SEG - 1) y_[o + r * N] = down(y[r]);
                if (KEEP && seg == 0) sa_[o + r * N] = sa[r];
                sa[r] = SEG == 1 ? sn[r] : __shfl_sync(~0u, sn[r], (n & 31) | (SEG - 1));
            }
        }
        if (KEEP && (t0 + GROUP) % _CHUNK_LEN_ == 0) {
            const long o = ((((long)blockIdx.y * H + blockIdx.x) * (T / _CHUNK_LEN_) + t0 / _CHUNK_LEN_) * C + seg * J) * C + row;
            EACH(j, J) EACH(r, ROWS) s_[o + j * C + r * N] = s[j][r];
        }
    }
}

// Threads 0 .. C-1 hold a row of D, the gradient of S, and give dv and g, the gradient of sa, which feeds back into D. Threads
// C .. 2C-1 hold a column of S and of D, and give the other gradients, which need every g of their step and feed nothing back.
// So the first run a group ahead of the second, and only they read the inputs.
__global__ void backward_kernel(const int T, const int H, In w_, In q_, In k_, In v_, In a_, In b_, In dy_, const float* __restrict__ s_, const float* __restrict__ sa_,
                                F_ dw_, F_ dq_, F_ dk_, F_ dv_, F_ da_, F_ db_) {
    struct Step { Vec w, lnw, q, k, b, a, dy, v, sa, g; };   // lnw = -exp(w): the decay's logarithm
    __shared__ Step steps[3][GROUP];   // one group being written, one read by the rows, one by the columns
    const bool columns = threadIdx.x >= C;
    const int i = threadIdx.x % C, step = H * C, R = T / GROUP;
    const long last = (((long)(blockIdx.y + 1) * T - 1) * H + blockIdx.x) * C + i;   // this channel in the last step; steps count from the end
    float d[C];
    EACH(j, C) d[j] = 0;
    if (!columns) {
        bf x[GROUP][7]; float x_sa[GROUP];
        auto fetch = [&](int r) {
            EACH(g, GROUP) {
                const long o = last - (long)min(r * GROUP + g, T - 1) * step;
                x[g][0] = w_[o]; x[g][1] = q_[o]; x[g][2] = k_[o]; x[g][3] = b_[o]; x[g][4] = a_[o]; x[g][5] = dy_[o]; x[g][6] = v_[o]; x_sa[g] = sa_[o];
            }
        };
        auto publish = [&](int slot) {
            EACH(g, GROUP) {
                Step& z = steps[slot][g]; const float lnw = -__expf(up(x[g][0]));
                z.lnw[i] = lnw; z.w[i] = __expf(lnw); z.q[i] = up(x[g][1]); z.k[i] = up(x[g][2]); z.b[i] = up(x[g][3]); z.a[i] = up(x[g][4]); z.dy[i] = up(x[g][5]); z.v[i] = up(x[g][6]); z.sa[i] = x_sa[g];
            }
        };
        fetch(0); publish(0); fetch(1);
        for (int r = 0, slot = 0; r < R; r++, slot = (slot + 1) % 3) {
            __syncthreads();
            publish((slot + 1) % 3); fetch(r + 2);
#pragma unroll 1
            for (int g = 0; g < GROUP; g++) {
                Step& z = steps[slot][g];
                float q[C], k[C], b[C], a[C], w[C], dv = 0, dsa = 0;
                const float dyi = z.dy[i];
                EACH(f, C / 4) z.q.get(4 * f, q + 4 * f);
                EACH(f, C / 4) z.k.get(4 * f, k + 4 * f);
                EACH(f, C / 4) z.b.get(4 * f, b + 4 * f);
                EACH(j, C) { d[j] = __fmaf_rn(dyi, q[j], d[j]); dv = __fmaf_rn(d[j], k[j], dv); dsa = __fmaf_rn(d[j], b[j], dsa); }
                z.g[i] = dsa; dv_[last - (long)(r * GROUP + g) * step] = down(dv);
                EACH(f, C / 4) z.a.get(4 * f, a + 4 * f);
                EACH(f, C / 4) z.w.get(4 * f, w + 4 * f);
                EACH(j, C) d[j] = __fmaf_rn(d[j], w[j], dsa * a[j]);
            }
        }
        __syncthreads();
    } else {
        const float4* const ends = (const float4*)(s_ + (((long)blockIdx.y * H + blockIdx.x) * (T / _CHUNK_LEN_) * C + i) * C);
        float4 next[C / 4]; float s[C];
        auto fetch_state = [&](int chunk) { const float4* from = ends + (long)max(T / _CHUNK_LEN_ - 1 - chunk, 0) * C * (C / 4); EACH(f, C / 4) next[f] = from[f]; };
        EACH(j, C) s[j] = 0;
        fetch_state(0);
        __syncthreads();
        for (int r = 0, slot = 0; r < R; r++, slot = (slot + 1) % 3) {
            __syncthreads();
            const bool new_chunk = r % (_CHUNK_LEN_ / GROUP) == 0;
            if (new_chunk) EACH(f, C / 4) { s[4 * f] = next[f].x; s[4 * f + 1] = next[f].y; s[4 * f + 2] = next[f].z; s[4 * f + 3] = next[f].w; }
#pragma unroll 1
            for (int g = 0; g < GROUP; g++) {
                Step& z = steps[slot][g];
                const float wi = z.w[i], iw = 1.0f / wi, lnw = z.lnw[i], qi = z.q[i], ki = z.k[i], bi = z.b[i], ai = z.a[i];
                float dy[C], v[C], sa[C], dsa[C], dq = 0, dw = 0, dk = 0, db = 0, da = 0;
                EACH(f, C / 4) z.dy.get(4 * f, dy + 4 * f);
                EACH(f, C / 4) z.v.get(4 * f, v + 4 * f);
                EACH(f, C / 4) z.sa.get(4 * f, sa + 4 * f);
                EACH(f, C / 4) z.g.get(4 * f, dsa + 4 * f);
                EACH(j, C) {
                    dq = __fmaf_rn(s[j], dy[j], dq);
                    s[j] = iw * __fmaf_rn(-bi, sa[j], __fmaf_rn(-ki, v[j], s[j]));
                    const float e = __fmaf_rn(qi, dy[j], d[j]);
                    dw = __fmaf_rn(e, s[j], dw); dk = __fmaf_rn(e, v[j], dk); db = __fmaf_rn(e, sa[j], db); da = __fmaf_rn(s[j], dsa[j], da);
                    d[j] = __fmaf_rn(wi, e, ai * dsa[j]);
                }
                const long o = last - (long)(r * GROUP + g) * step;
                dq_[o] = down(dq); dw_[o] = down(dw * wi * lnw); dk_[o] = down(dk); db_[o] = down(db); da_[o] = down(da);
            }
            if (new_chunk) fetch_state(r / (_CHUNK_LEN_ / GROUP) + 1);
        }
    }
}

template <int ROWS, int SEG>
void launch_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*a, bf*b, bf*y, float*s, float*sa, cudaStream_t stream) {
    const dim3 heads(H, B), threads(C * SEG / ROWS);
    if (s) { forward_kernel<ROWS, SEG, true><<<heads, threads, 0, stream>>>(T,H,w,q,k,v,a,b,y,s,sa); }
    else { forward_kernel<ROWS, SEG, false><<<heads, threads, 0, stream>>>(T,H,w,q,k,v,a,b,y,s,sa); }
}

int multiprocessors() {   // of the current device
    static thread_local int known = -1, count = 0;
    int device; cudaGetDevice(&device);
    if (device != known) { cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device); known = device; }
    return count;
}

#endif   // which card

#endif

// s, sa null: the states are not kept
void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa, cudaStream_t stream) {
#ifdef WKV7_USE_PLAIN
    forward_kernel<<<dim3(H,B), dim3(_C_), 0, stream>>>(T,H,w,q,k,v,z,a,y,s,sa);
#else
    assert(T % GROUP == 0);
#ifdef WKV7_FOR_AMD
    launch_forward(B,T,H,w,q,k,v,z,a,y,s,sa,stream);
#else
    const int heads = B * H, sms = multiprocessors();
    if (heads > 2 * sms) launch_forward<2, 1>(B,T,H,w,q,k,v,z,a,y,s,sa,stream);
    else if (heads > sms || s) launch_forward<1, 1>(B,T,H,w,q,k,v,z,a,y,s,sa,stream);
    else launch_forward<1, 2>(B,T,H,w,q,k,v,z,a,y,s,sa,stream);
#endif
#endif
}
void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da, cudaStream_t stream) {
    assert(T%_CHUNK_LEN_ == 0);
#ifdef WKV7_USE_PLAIN
    backward_kernel<<<dim3(H,B), dim3(_C_), 0, stream>>>(T,H,w,q,k,v,z,a,dy,s,sa,dw,dq,dk,dv,dz,da);
#else
    backward_kernel<<<dim3(H,B), dim3(2 * _C_), 0, stream>>>(T,H,w,q,k,v,z,a,dy,s,sa,dw,dq,dk,dv,dz,da);
#endif
}

}  // namespace RWKV_OP_NS
