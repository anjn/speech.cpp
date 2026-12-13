#pragma once

#include "ggml.h"

namespace irodori {

ggml_tensor * text_gelu_mul_q8(ggml_context * ctx, ggml_tensor * activation, ggml_tensor * gate);

}  // namespace irodori
