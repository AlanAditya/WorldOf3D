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

// detach(): keeps a view's data after its parent and its graph are gone, including views that start
// inside the parent's allocation (the last holder frees the allocation's start, kept in its count),
// and evaluates a lazy matrix first.
static void check_detach() {
    // view(parent) is detached inside the scope; the parent dies with it; `at(k)` is the k-th element.
    auto outlives = [](const char* what, const std::function<matrix(matrix)>& view, int parent_size,
                       const std::function<float(size_t)>& at) {
        matrix v;
        {
            matrix parent = matrix::arange(0, parent_size, 1, dtype::Float);
            v = view(parent);
            v.eval_cpu();
            v.detach();
        }
        if (v.tape) throw std::runtime_error(std::string("view lifetime: detach kept the tape of ") + what);
        matrix c = v.astype(v.type, true);
        c.eval_cpu();
        for (size_t k = 0; k < c.total_size; k++)
            if (((float*)c.buffer)[k] != at(k)) throw std::runtime_error(std::string("view lifetime: wrong values after detaching ") + what);
    };
    outlives("a slice at 0 through reshapes", [](matrix p) { return p.slice(R(0, 8), 0).unsqueeze(0).squeeze(0); }, 16, [](size_t k) { return float(k); });
    outlives("an offset slice", [](matrix p) { return p.slice(R(3, 11), 0); }, 16, [](size_t k) { return float(3 + k); });
    outlives("a transposed offset slice", [](matrix p) { return p.reshape(4, 8).slice(R(1, 3), 0).transpose({1, 0}); }, 32,
             [](size_t k) { return float(8 * (1 + k % 2) + k / 2); });
    outlives("an offset slice of a slice at 0", [](matrix p) { return p.slice(R(0, 12), 0).slice(R(2, 10), 0); }, 16, [](size_t k) { return float(2 + k); });
    matrix lazy = matrix::arange(3, 11, 1, dtype::Float);
    lazy.detach();
    check_values(lazy, 3);
    // The static forms: one eval for all (a node shared by two of them, and an offset slice), then each detached.
    matrix base = matrix::arange(0, 8, 1, dtype::Float);
    matrix a = base + 3.0f;
    std::vector<matrix> rest{a + 0.0f, matrix::arange(3, 11, 1, dtype::Float)};
    matrix offset;
    { matrix parent = matrix::arange(0, 16, 1, dtype::Float); offset = parent.slice(R(3, 11), 0); matrix::detach(a, rest, offset); }
    if (a.tape || rest[0].tape || rest[1].tape || offset.tape) throw std::runtime_error("view lifetime: static detach kept a tape");
    check_values(a, 3); check_values(rest[0], 3); check_values(rest[1], 3); check_values(offset, 3);
    matrix im, re;
    {
        matrix z = matrix::zeros({8}, dtype::Complex64);
        im = matrix::imag(z); re = matrix::real(z);
        im.eval_cpu(); re.eval_cpu();
        im.detach(); re.detach();
    }
    for (int k = 0; k < 8; k++)
        if (((float*)im.buffer)[2 * k] != 0.0f || ((float*)re.buffer)[2 * k] != 0.0f)
            throw std::runtime_error("view lifetime: wrong complex part after detach");
}

int main() { @autoreleasepool {
    for (const char* name : {"slice", "slice_nested", "reshape_view_offset", "reshape_view_squeeze",
                             "reshape_owning_offset", "reshape_view_base"}) {
        check_view(name, false);
        check_view(name, true);
    }
    check_jit_rebinding();
    check_detach();
    puts("Slice and reshape view lifetimes: CPU, Metal, JIT and detach passed");
} }
