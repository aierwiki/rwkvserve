#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
using bf = __nv_bfloat16;

// Built once per package and head size with -DRWKV_OP_NS=<name> (e.g. rwkvserve_wind_backstepping_h64); the
// loader calls torch.ops.<name>.forward/backward. Unique names let several builds (other head sizes, other
// packages that register the official "wind_backstepping") share a process. TORCH_LIBRARY and
// TORCH_LIBRARY_IMPL stringify/paste their namespace argument, hence the extra expansion step.
#ifndef RWKV_OP_NS
#error "compile with -DRWKV_OP_NS=<namespace>"
#endif
#define RWKV_TORCH_LIBRARY_EXPANDED(ns, m) TORCH_LIBRARY(ns, m)
#define RWKV_TORCH_LIBRARY_IMPL_EXPANDED(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

// Kernels launch on PyTorch's current stream of the inputs' device (not the legacy default stream): see wkv7s_op.cpp.

namespace RWKV_OP_NS {

void cuda_forward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*y, float*s, float*sa, cudaStream_t stream);

void forward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &y, torch::Tensor &s, torch::Tensor &sa) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    const at::cuda::OptionalCUDAGuard guard(device_of(w));
    cuda_forward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)y.data_ptr(), (float*)s.data_ptr(), (float*)sa.data_ptr(), at::cuda::getCurrentCUDAStream(w.get_device()));
}

void cuda_backward(int B, int T, int H, bf*w, bf*q, bf*k, bf*v, bf*z, bf*a, bf*dy, float*s, float*sa, bf*dw, bf*dq, bf*dk, bf*dv, bf*dz, bf*da, cudaStream_t stream);

void backward(torch::Tensor &w, torch::Tensor &q, torch::Tensor &k, torch::Tensor &v, torch::Tensor &z, torch::Tensor &a, torch::Tensor &dy,
        torch::Tensor &s, torch::Tensor &sa, torch::Tensor &dw, torch::Tensor &dq, torch::Tensor &dk, torch::Tensor &dv, torch::Tensor &dz, torch::Tensor &da) {
    int B = w.sizes()[0], T = w.sizes()[1], H = w.sizes()[2];
    const at::cuda::OptionalCUDAGuard guard(device_of(w));
    cuda_backward(B, T, H, (bf*)w.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)z.data_ptr(), (bf*)a.data_ptr(), (bf*)dy.data_ptr(), 
            (float*)s.data_ptr(), (float*)sa.data_ptr(), (bf*)dw.data_ptr(), (bf*)dq.data_ptr(), (bf*)dk.data_ptr(), (bf*)dv.data_ptr(), (bf*)dz.data_ptr(), (bf*)da.data_ptr(), at::cuda::getCurrentCUDAStream(w.get_device()));
}

}  // namespace RWKV_OP_NS

RWKV_TORCH_LIBRARY_EXPANDED(RWKV_OP_NS, m) {
    m.def("forward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor(a!) y, Tensor(b!) s, Tensor(c!) sa) -> ()");
    m.def("backward(Tensor w, Tensor q, Tensor k, Tensor v, Tensor z, Tensor a, Tensor dy, Tensor s, Tensor sa, Tensor(a!) dw, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, Tensor(e!) dz, Tensor(f!) da) -> ()");
}

RWKV_TORCH_LIBRARY_IMPL_EXPANDED(RWKV_OP_NS, CUDA, m) {
    m.impl("forward", &RWKV_OP_NS::forward);
    m.impl("backward", &RWKV_OP_NS::backward);
}
