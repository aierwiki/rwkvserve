#include <torch/extension.h>
#include "ATen/ATen.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// The loader builds this file once per package and head size with -DRWKV_OP_NS=<name> (e.g. rwkvserve_wkv7s_h64)
// and calls torch.ops.<name>.*: the TORCH_LIBRARY namespace and the C++ symbols then differ between builds, so
// several of them (other head sizes, other packages that build the official kernels under their usual
// "wkv7s_custom") can be loaded into one process. TORCH_LIBRARY stringifies its argument, hence the extra
// expansion step.
#ifndef RWKV_OP_NS
#error "compile with -DRWKV_OP_NS=<namespace>"
#endif
#define RWKV_TORCH_LIBRARY_EXPANDED(ns, m) TORCH_LIBRARY(ns, m)

// Kernels launch on PyTorch's current stream of the state's device (not the legacy default stream), so they order
// correctly with the surrounding PyTorch ops on side streams and can be captured in CUDA graphs. hipify maps the
// stream and guard APIs for ROCm builds.

namespace RWKV_OP_NS {

void cuda_forward_fp16(int B, int T, int C, int H, float *state, at::Half *r, at::Half *w, at::Half *k, at::Half *v, at::Half *a, at::Half *b, at::Half *y, cudaStream_t stream);
void cuda_forward_bf16(int B, int T, int C, int H, float *state, at::BFloat16 *r, at::BFloat16 *w, at::BFloat16 *k, at::BFloat16 *v, at::BFloat16 *a, at::BFloat16 *b, at::BFloat16 *y, cudaStream_t stream);
void cuda_forward_fp32(int B, int T, int C, int H, float *state, float *r, float *w, float *k, float *v, float *a, float *b, float *y, cudaStream_t stream);

void forward_fp16(int64_t B, int64_t T, int64_t C, int64_t H, torch::Tensor &state, torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &y) {
    const at::cuda::OptionalCUDAGuard guard(device_of(state));
    cuda_forward_fp16(B, T, C, H, state.data_ptr<float>(), r.data_ptr<at::Half>(), w.data_ptr<at::Half>(), k.data_ptr<at::Half>(), v.data_ptr<at::Half>(), a.data_ptr<at::Half>(), b.data_ptr<at::Half>(), y.data_ptr<at::Half>(), at::cuda::getCurrentCUDAStream(state.get_device()));
}

void forward_bf16(int64_t B, int64_t T, int64_t C, int64_t H, torch::Tensor &state, torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &y) {
    const at::cuda::OptionalCUDAGuard guard(device_of(state));
    cuda_forward_bf16(B, T, C, H, state.data_ptr<float>(), r.data_ptr<at::BFloat16>(), w.data_ptr<at::BFloat16>(), k.data_ptr<at::BFloat16>(), v.data_ptr<at::BFloat16>(), a.data_ptr<at::BFloat16>(), b.data_ptr<at::BFloat16>(), y.data_ptr<at::BFloat16>(), at::cuda::getCurrentCUDAStream(state.get_device()));
}

void forward_fp32(int64_t B, int64_t T, int64_t C, int64_t H, torch::Tensor &state, torch::Tensor &r, torch::Tensor &w, torch::Tensor &k, torch::Tensor &v, torch::Tensor &a, torch::Tensor &b, torch::Tensor &y) {
    const at::cuda::OptionalCUDAGuard guard(device_of(state));
    cuda_forward_fp32(B, T, C, H, state.data_ptr<float>(), r.data_ptr<float>(), w.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), at::cuda::getCurrentCUDAStream(state.get_device()));
}

}  // namespace RWKV_OP_NS

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_fp16", &RWKV_OP_NS::forward_fp16, "wkv7s forward fp16");
    m.def("forward_bf16", &RWKV_OP_NS::forward_bf16, "wkv7s forward bf16");
    m.def("forward_fp32", &RWKV_OP_NS::forward_fp32, "wkv7s forward fp32");
}

RWKV_TORCH_LIBRARY_EXPANDED(RWKV_OP_NS, m) {
    m.def("forward_fp16", RWKV_OP_NS::forward_fp16);
    m.def("forward_bf16", RWKV_OP_NS::forward_bf16);
    m.def("forward_fp32", RWKV_OP_NS::forward_fp32);
}
