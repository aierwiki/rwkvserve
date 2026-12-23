// One RWKV-7 block of an inference pass as one call (fused_block.py):
//
//     x_mid = x + time_mix(ln1(x));   out = x_mid + channel_mix(ln2(x_mid))
//
// PyTorch's own matrix products and norms, the WKV kernels, and the kernels of block_cuda.cu for the arithmetic between
// them, on the same operands and rounded at the same places as in model.py, so with the same bits.
//
// Low-rank adapters ("lora"): y += B (A x) * scale for the six linear maps, and offsets of the decay's and the learning
// rate's pre-activations; each adapter works on its own rows of [B * T, C].
#include <torch/extension.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

#ifndef RWKV_OP_NS
#error "compile with -DRWKV_OP_NS=<namespace>"
#endif
#define RWKV_STR_(x) #x
#define RWKV_STR(x) RWKV_STR_(x)
#define RWKV_TORCH_LIBRARY_EXPANDED(ns, m) TORCH_LIBRARY(ns, m)
#define RWKV_TORCH_LIBRARY_IMPL_EXPANDED(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

namespace RWKV_OP_NS {

using at::Tensor;
using List = std::vector<Tensor>;
using Opt = c10::optional<Tensor>;

// block_cuda.cu
List block_mix(const Tensor& x, const Tensor& prev, const List& p, int64_t T, const Tensor& keep);
void block_act(const Tensor& y, const Tensor& z);
void block_pre(const List& t, const List& off, at::ArrayRef<double> scale, at::IntArrayRef start, at::IntArrayRef end,
               const Tensor& slot, int64_t order);
void block_post(const Tensor& y, const Tensor& r, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& r_k, int64_t order);
void block_relu2(const Tensor& h);
void block_add(const Tensor& x, const Tensor& y, const Tensor& last, const Tensor& state, int64_t T);
Tensor block_take_rows(const List& x, const Tensor& rows);
void block_add_rows(const List& y, const Tensor& rows, const Tensor& d);
List block_head_sum(const Tensor& x, int64_t order);

namespace {

constexpr int64_t HEAD = 64, CHUNK = 16;   // the WKV kernels' head size, and the length the one without a state works in

// The order of `p`, the block's weights. fused_block.py lists them the same way. Layer 0 has no V0, V1, V2 (empty tensors).
enum Weight {
    LN1_W, LN1_B, X_R, X_W, X_K, X_V, X_A, X_G, W0, W1, W2, A0, A1, A2, V0, V1, V2, G1, G2, K_K, K_A, R_K,
    REC, KEY, VAL, OUT, LNX_W, LNX_B, LN2_W, LN2_B, FX_K, FKEY, FVAL, N_WEIGHTS
};
enum Map { M_REC, M_KEY, M_VAL, M_OUT, M_FKEY, M_FVAL, N_MAPS };
constexpr int PER_ADAPTER = 2 * N_MAPS + 2;   // tensors of one adapter: A, B of every map, then the offsets w0, a0

// The WKV kernels, in their own extensions (names from operators/wkv_loader.py).
void wkv_with_state(int64_t B, int64_t T, int64_t C, Tensor& state, Tensor& r, Tensor& w, Tensor& k, Tensor& v, Tensor& a, Tensor& b, Tensor& y) {
    using F = void(int64_t, int64_t, int64_t, int64_t, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&);
    static const auto f = c10::Dispatcher::singleton().findSchemaOrThrow(RWKV_STR(RWKV_NS_WKV7S) "::forward_bf16", "").typed<F>();
    f.call(B, T, C, C / HEAD, state, r, w, k, v, a, b, y);
}

void wkv_from_zero(Tensor& w, Tensor& r, Tensor& k, Tensor& v, Tensor& a, Tensor& b, Tensor& y) {
    using F = void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&);
    static const auto f = c10::Dispatcher::singleton().findSchemaOrThrow(RWKV_STR(RWKV_NS_WKV7) "::forward", "").typed<F>();
    Tensor s = at::empty({0}, y.options().dtype(at::kFloat)), sa = s;   // backward's states: not kept
    f.call(w, r, k, v, a, b, y, s, sa);
}

struct Lora {
    const List& t;                   // PER_ADAPTER tensors per adapter
    Tensor rows, slot;               // undefined: adapter j works on the rows from starts[j] on
    at::IntArrayRef starts, cuts;    // else on rows[cuts[j] : cuts[j + 1]], and slot[row] is a row's place there
    at::ArrayRef<double> scales;
    int J;

    int64_t count(int j) const { return cuts[j + 1] - cuts[j]; }
    Tensor delta(int j, int m, const Tensor& x) const {
        Tensor d = at::mm(at::mm(x, t[j * PER_ADAPTER + 2 * m].t()), t[j * PER_ADAPTER + 2 * m + 1].t());
        return scales[j] == 1 ? d : d.mul_(scales[j]);
    }
    // y[k] += delta(x[k]) for the k-th of `maps`
    void add(at::ArrayRef<int> maps, const List& x, const List& y) const {
        if (J == 0) return;
        if (!rows.defined()) {
            for (size_t k = 0; k < maps.size(); k++)
                for (int j = 0; j < J; j++)
                    y[k].narrow(0, starts[j], count(j)).add_(delta(j, maps[k], x[k].narrow(0, starts[j], count(j))));
            return;
        }
        const Tensor in = block_take_rows(x, rows);
        const Tensor d = at::empty({static_cast<int64_t>(maps.size()), rows.numel(), y[0].size(1)}, y[0].options());
        for (size_t k = 0; k < maps.size(); k++) {
            for (int j = 0; j < J; j++) {
                const Tensor *ab = &t[j * PER_ADAPTER + 2 * maps[k]], out = d[k].narrow(0, cuts[j], count(j));
                Tensor dj = out;
                at::mm_out(dj, at::mm(in[k].narrow(0, cuts[j], count(j)), ab[0].t()), ab[1].t());
                if (scales[j] != 1) dj.mul_(scales[j]);
            }
        }
        block_add_rows(y, rows, d);
    }
    void pre(const List& tensors, int64_t order) const {
        List off;
        std::vector<int64_t> start, end;
        for (int j = 0; j < J; j++) {
            off.push_back(t[(j + 1) * PER_ADAPTER - 2]);
            off.push_back(t[(j + 1) * PER_ADAPTER - 1]);
            start.push_back(rows.defined() ? cuts[j] : starts[j]);
            end.push_back(start[j] + count(j));
        }
        block_pre(tensors, off, scales, start, end, slot, order);
    }
};

bool supported(const Tensor& x, const Tensor& v_first, const List& state, const List& p, const Lora& lora) {
    const auto on = [&](const Tensor& t) { return t.defined() && t.device() == x.device() && t.is_contiguous(); };
    const auto ok = [&](const Tensor& t, int64_t numel) { return on(t) && t.numel() == numel && t.scalar_type() == at::kBFloat16; };
    const auto mat = [&](const Tensor& t, int64_t rows, int64_t cols) {
        return ok(t, rows * cols) && t.dim() == 2 && t.size(0) == rows;
    };
    // At least 32 sums per reduction: PyTorch adds in another order below that. At most 65,535 x 8 rows: a launch's limit.
    if (x.dim() != 3 || x.size(2) % HEAD != 0 || !ok(x, x.numel()) || x.numel() < 32 * HEAD || x.size(0) * x.size(1) > 65535 * 8
        || p.size() != N_WEIGHTS)
        return false;
    const int64_t B = x.size(0), C = x.size(2), F = p[FVAL].dim() == 2 ? p[FVAL].size(1) : 0;
    const bool gate = p[V0].numel() > 0;
    if (gate && !(ok(v_first, x.numel()) && v_first.sizes() == x.sizes())) return false;
    for (int i : {LN1_W, LN1_B, X_R, X_W, X_K, X_V, X_A, X_G, W0, A0, K_K, K_A, R_K, LNX_W, LNX_B, LN2_W, LN2_B, FX_K})
        if (!ok(p[i], C)) return false;
    if (gate && !ok(p[V0], C)) return false;
    for (int i : {REC, KEY, VAL, OUT})
        if (!mat(p[i], C, C)) return false;
    if (!mat(p[FKEY], F, C) || !mat(p[FVAL], C, F)) return false;
    for (int i : {W1, A1, V1, G1}) {
        if (i == V1 && !gate) continue;
        const int64_t r = p[i].dim() == 2 ? p[i].size(1) : 0;
        if (r == 0 || !mat(p[i], C, r) || !mat(p[i + 1], r, C)) return false;
    }
    if (!state.empty()) {
        if (state.size() != 3) return false;
        for (int i : {0, 2})
            if (!on(state[i]) || state[i].numel() != B * C
                || (state[i].scalar_type() != at::kBFloat16 && state[i].scalar_type() != at::kFloat)) return false;
        if (!on(state[1]) || state[1].numel() != B * C * HEAD || state[1].scalar_type() != at::kFloat) return false;
    }
    if (static_cast<int>(lora.t.size()) != lora.J * PER_ADAPTER) return false;
    for (int j = 0; j < lora.J; j++) {
        for (int m = 0; m < N_MAPS; m++) {
            const Tensor &a = lora.t[j * PER_ADAPTER + 2 * m], &b = lora.t[j * PER_ADAPTER + 2 * m + 1];
            const int64_t r = a.dim() == 2 ? a.size(0) : 0;
            if (r == 0 || !mat(a, r, m == M_FVAL ? F : C) || !mat(b, m == M_FKEY ? F : C, r)) return false;
        }
        for (int i : {2, 1})
            if (!ok(lora.t[(j + 1) * PER_ADAPTER - i], C)) return false;
    }
    return true;
}

} // namespace

// state: att_x_prev, att_kv, ffn_x_prev, or nothing for a pass from zero that leaves no state. inplace: the new state is
// written there; otherwise new fp32 tensors are returned. Returns (output, v_first[, new state]), or nothing if a tensor is
// not what this path computes with.
List forward(const Tensor& x, const Tensor& v_first, const List& state, const List& p, const List& lora_tensors, const Opt& rows,
             const Opt& slot, at::IntArrayRef starts, at::IntArrayRef cuts, at::ArrayRef<double> scales, at::ArrayRef<double> eps,
             int64_t order, bool inplace) {
    const Lora lora{lora_tensors, rows.value_or(Tensor()), slot.value_or(Tensor()), starts, cuts, scales, static_cast<int>(scales.size())};
    if (!supported(x, v_first, state, p, lora)) return {};
    at::AutoDispatchBelowADInplaceOrView below_autograd;
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    const int64_t B = x.size(0), T = x.size(1), C = x.size(2), BT = B * T;
    const bool gate = p[V0].numel() > 0, stateful = !state.empty();
    const Tensor none, in = x.view({BT, C});
    const auto norm = [&](const Tensor& t, int w, double e) { return std::get<0>(at::native_layer_norm(t.view({B, T, C}), {C}, p[w], p[w + 1], e)).view({BT, C}); };
    Tensor prev[2], kept[2], next[2], kv;   // of time mix and channel mix: kept: written by the token shift itself
    if (stateful) {
        for (int i : {0, 1}) {
            prev[i] = state[2 * i];
            if (!inplace) next[i] = at::empty({B, C}, x.options().dtype(at::kFloat));
            else (T == 1 && prev[i].scalar_type() == at::kBFloat16 ? kept[i] : next[i]) = prev[i];
        }
        kv = inplace ? state[1] : state[1].clone();
    }

    // time mix
    const Tensor x1 = norm(in, LN1_W, eps[0]);
    List m = block_mix(x1, prev[0], {p[X_R], p[X_W], p[X_K], p[X_V], p[X_A], p[X_G]}, T, kept[0]);
    Tensor r = at::mm(m[0], p[REC].t()), k = at::mm(m[2], p[KEY].t()), v = at::mm(m[3], p[VAL].t());
    lora.add({M_REC, M_KEY, M_VAL}, {m[0], m[2], m[3]}, {r, k, v});
    Tensor w = at::mm(m[1], p[W1]), g = at::mm(m[5], p[G1]), a = at::mm(at::mm(m[4], p[A1]), p[A2]);
    Tensor z = gate ? at::mm(at::mm(m[3], p[V1]), p[V2]) : at::empty_like(k);
    m.clear();
    block_act(w, g);
    w = at::mm(w, p[W2]);
    g = at::mm(g, p[G2]);
    lora.pre({p[W0], p[A0], gate ? p[V0] : none, p[K_K], p[K_A], gate ? v_first : none, k, v, w, a, z}, order);
    Tensor y;
    if (stateful) {
        y = at::empty_like(r);
        wkv_with_state(B, T, C, kv, r, w, k, v, z, a, y);
    } else {
        const int64_t pad = (CHUNK - T % CHUNK) % CHUNK;   // steps that leave the state as it is, as in wkv_loader.py
        const auto heads = [&](const Tensor& t, double value) {
            const Tensor u = t.view({B, T, C});
            return (pad ? at::constant_pad_nd(u, {0, 0, 0, pad}, value) : u).view({B, T + pad, C / HEAD, HEAD});
        };
        Tensor q[6] = {heads(w, -20.0), heads(r, 0), heads(k, 0), heads(v, 0), heads(z, 0), heads(a, 0)};
        y = at::empty_like(q[0]);
        wkv_from_zero(q[0], q[1], q[2], q[3], q[4], q[5], y);
        y = y.view({B, T + pad, C}).narrow(1, 0, T).contiguous().view({BT, C});   // reshape would leave the gaps when T = 1, and the norm takes none
    }
    w = a = z = none;
    y = std::get<0>(at::native_group_norm(y, p[LNX_W], p[LNX_B], BT, C, 1, C / HEAD, eps[1]));
    block_post(y, r, k, v, g, p[R_K], order);
    r = k = g = none;
    Tensor mid = at::mm(y, p[OUT].t());
    lora.add({M_OUT}, {y}, {mid});
    block_add(in, mid, x1, next[0], T);

    // channel mix
    const Tensor x2 = norm(mid, LN2_W, eps[2]);
    y = block_mix(x2, prev[1], {p[FX_K]}, T, kept[1])[0];
    Tensor h = at::mm(y, p[FKEY].t());
    lora.add({M_FKEY}, {y}, {h});
    block_relu2(h);
    Tensor out = at::mm(h, p[FVAL].t());
    lora.add({M_FVAL}, {h}, {out});
    block_add(mid, out, x2, next[1], T);

    List result{out.view({B, T, C}), gate ? v_first : v.view({B, T, C})};
    if (stateful && !inplace) result.insert(result.end(), {next[0], kv, next[1]});
    return result;
}

}  // namespace RWKV_OP_NS

RWKV_TORCH_LIBRARY_EXPANDED(RWKV_OP_NS, m) {
    m.def("forward(Tensor x, Tensor v_first, Tensor[] state, Tensor[] p, Tensor[] lora, Tensor? rows, Tensor? slot, int[] starts, "
          "int[] cuts, float[] scales, float[] eps, int order, bool inplace) -> Tensor[]");
    m.def("head_sum(Tensor x, int order) -> Tensor[]");
}

RWKV_TORCH_LIBRARY_IMPL_EXPANDED(RWKV_OP_NS, CUDA, m) {
    m.impl("forward", &RWKV_OP_NS::forward);
    m.impl("head_sum", &RWKV_OP_NS::block_head_sum);
}
