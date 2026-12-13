// Standalone Objective-C++ regression for borrowed slice/reshape buffer lifetimes.
// Link against the matrix standalone target and run under AddressSanitizer; the
// checks intentionally let offset views be the final live graph handles.
#include "matrix.h"
#include "primitives.cpp"
#include <stdexcept>
#include <string>
#include <functional>

static matrix make_view(const std::string& name) {
    if (name == "slice") return matrix::arange(0, 16, 1, dtype::Float).slice(R(3, 11), 0);
    if (name == "slice_nested") return matrix::arange(0, 16, 1, dtype::Float).slice(R(1, 14), 0).slice(R(2, 10), 0);
    if (name == "reshape_view_offset") return matrix::arange(0, 16, 1, dtype::Float).slice(R(3, 11), 0).unsqueeze(0);
    if (name == "reshape_view_squeeze") return matrix::arange(0, 16, 1, dtype::Float).slice(R(3, 11), 0).unsqueeze(0).squeeze(0);
    if (name == "reshape_owning_offset") return matrix::arange(0, 16, 1, dtype::Float).slice(R(3, 11), 0).reshape(2, 4);
    if (name == "reshape_view_base") return matrix::arange(3, 11, 1, dtype::Float).reshape(2, 4);
    throw std::invalid_argument("unknown view test");
}

static void check_values(const matrix& v, int start) {
    if (v.total_size != 8) throw std::runtime_error("view lifetime: incorrect shape");
    const float* values = static_cast<const float*>(v.buffer);
    for (int i = 0; i < 8; ++i)
        if (values[i] != float(start + i)) throw std::runtime_error("view lifetime: incorrect values");
}

static void check_view(const std::string& name, bool metal) {
    for (int iter = 0; iter < 20; ++iter) {
        matrix view = make_view(name);
        if (name.find("reshape_") == 0) {
            auto* primitive = dynamic_cast<ReshapePrimitive*>(view.tape);
            if (!primitive || primitive->REQUIRES_NEW_BUFFER != (name == "reshape_owning_offset"))
                throw std::runtime_error("view lifetime: wrong reshape ownership branch");
        }
        view.compile_cpu(); view.execute_cpu();
        check_values(view, 3);
        auto* counter = view.refCount;
        auto refs = counter->load();
        for (int pass = 0; pass < 3; ++pass) {
            view.clear_trace_checks();
            if (metal) { view.compile_metal(); view.execute_metal(); }
            else { view.compile_cpu(); view.execute_cpu(); }
            if (view.refCount != counter || counter->load() != refs)
                throw std::runtime_error("view lifetime: reference count drift");
            check_values(view, 3);
        }
    }
    // A copied handle outlives the original handle and its local input chain.
    matrix survivor;
    {
        matrix original = make_view(name);
        original.eval_cpu();
        survivor = original;
    }
    check_values(survivor, 3);
}

static void check_jit_rebinding() {
    for (int kind = 0; kind < 4; ++kind) {
        auto fn = matrix::jit_graph_gpu([kind](matrix input) {
            matrix view = input.slice(R(3, 11), 0);
            if (kind == 1) return matrix::floor(view.unsqueeze(0));
            if (kind == 2) return matrix::floor(view.unsqueeze(0).squeeze(0));
            if (kind == 3) return matrix::floor(view.reshape(2, 4));
            return matrix::floor(view);
        }, matrix::zeros({16}));
        matrix previous;
        for (int i = 0; i < 20; ++i) {
            matrix input = matrix::arange(10 * i, 10 * i + 16, 1, dtype::Float);
            input.eval_cpu();
            const auto baseline = input.refCount->load();
            {
                matrix result = fn(input);
                result.eval_metal();
                check_values(result, 10 * i + 3);
            }
            if (i && previous.refCount->load() != baseline)
                throw std::runtime_error("view lifetime: previous JIT input still held");
            previous = std::move(input);
        }
    }
}

int main() { @autoreleasepool {
    for (const char* name : {"slice", "slice_nested", "reshape_view_offset", "reshape_view_squeeze",
                             "reshape_owning_offset", "reshape_view_base"}) {
        check_view(name, false);
        check_view(name, true);
    }
    check_jit_rebinding();
    puts("Slice and reshape view lifetimes: CPU, Metal and JIT passed");
} }
