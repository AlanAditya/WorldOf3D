#pragma once
// Included by MatrixH.mm's computational_graphV2 and by the standalone test harness.
// Inputs are mirrored exactly by the temporary test_mlx_pointwise.py verification.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pointwise_tests {
inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(std::string("Pointwise regression: ") + reason);
}
inline std::vector<matrix> fixtures() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    matrix x = matrix::arange(-12, 12, 1, dtype::Float).reshape(2, 3, 4).transpose({2, 0, 1}) / 8.0f;
    matrix y = matrix::of<float>({1, -1, 0, -0.0f}).reshape(4, 1, 1);
    matrix a = matrix::arange(-12, 12, 1, dtype::Float).reshape(2, 1, 3, 4).transpose({3, 0, 2, 1});
    matrix b = matrix::arange(-5, 5, 1, dtype::Float).reshape(1, 2, 1, 5);
    matrix cond = matrix::of<int>({0, 1, 0, 1, 1});
    matrix specials = matrix::of<float>({nan, inf, -inf, -0.0f});
    matrix choose = matrix::of<int>({0, 0, 0, 1});
    std::vector<matrix> out{
        matrix::arctan2(x, y), matrix::arcsin(x), matrix::floor(x),
        matrix::greater(a, b), matrix::less(a, b),
        matrix::logical_and(matrix::greater(a, 0), matrix::less(b, 3)),
        matrix::where(cond, a, b),
        matrix::where(choose, specials, 7.0f),
        matrix::where(matrix::of<int>({1, 0, 1}), matrix::full({3}, INT32_MAX, dtype::Int32), matrix::scalar(-1)),
        matrix::full({2, 3}, inf, dtype::Float), matrix::full({4097}, INT32_MAX, dtype::Int32),
        matrix::arange(5, -3, -2, dtype::Int32), matrix::arange(-1, 1, .125, dtype::Float),
        matrix::arange(0, 3, .5, dtype::Int32), matrix::arange(2, 2, 1, dtype::Int32),
        matrix::arctan2(matrix::scalar(-1.0f), matrix::scalar(-1.0f)),
        matrix::floor(matrix::of<int64_t>({INT64_C(9007199254740993), INT64_C(-9007199254740993)})),
        matrix::logical_and(matrix::of<float>({nan, -0.0f, 1, -1}), matrix::scalar(true)),
        matrix::where(cond, 2.5f, matrix::arange(5, dtype::Int32)),
        matrix::full({}, 9, dtype::Int32), matrix::full({2, 0, 3}, 9, dtype::Int32),
        matrix::full({2, 3}, matrix::of<int>({3, 4, 5}), dtype::Int32),
        matrix::where(matrix::scalar(true), matrix::scalar(inf), matrix::scalar(nan)),
        matrix::where(matrix::scalar(false), matrix::scalar(nan), matrix::scalar(-inf)),
        matrix::arctan2(matrix::of<float>({0.0f, -0.0f, 0.0f, -0.0f}), matrix::of<float>({0.0f, 0.0f, -0.0f, -0.0f})),
        matrix::floor(matrix::of<float>({inf, -inf, nan, -0.0f})),
    };
    matrix hi = matrix::arange(0, 256, 1, dtype::Float).reshape(std::vector<size_m>{2,2,2,2,2,2,2,2}).transpose({7,5,3,1,6,4,2,0});
    out.push_back(matrix::floor(hi));
    out.push_back(matrix::where(matrix::greater(hi, 128), hi, matrix::scalar(-1.0f)));
    matrix offset = matrix::arange(0, 30, 1, dtype::Float).reshape(5,6).slice({R(1,5), R(1,6)}).T();
    out.push_back(matrix::arctan2(offset, matrix::scalar(2.0f)));
    matrix gx = matrix::of<float>({-.75f, -.25f, .25f, .75f});
    out.push_back(matrix::grad([](matrix v) { return matrix::arcsin(v).sum(); })(gx));
    auto grads = matrix::grad([](std::vector<matrix> v) { return matrix::arctan2(v[0], v[1]).sum(); })
        ({gx.reshape(4,1), matrix::of<float>({1,2,3}).reshape(1,3)});
    out.insert(out.end(), grads.begin(), grads.end());
    auto where_grads = matrix::grad([](std::vector<matrix> v) {
        return matrix::where(matrix::of<int>({1,0,1}), v[0], v[1]).sum();
    })({matrix::of<float>({2,3}).reshape(2,1), matrix::of<float>({4,5,6})});
    out.insert(out.end(), where_grads.begin(), where_grads.end());
    out.push_back(matrix::grad([](matrix v) { return matrix::floor(v).sum(); })(gx));
    // Every supported real dtype, including exact 64-bit values (no float intermediates).
    for (dtype t : {dtype::Float, dtype::Float16, dtype::UInt8, dtype::Int32, dtype::Int16,
                   dtype::UInt32, dtype::UInt16, dtype::Bool, dtype::Int8, dtype::BFloat16,
                   dtype::Int64, dtype::UInt64}) {
        matrix v = matrix::full({17}, 3, t);
        out.push_back(v);
        out.push_back(matrix::floor(v));
        out.push_back(matrix::greater(v, matrix::scalar(2, t)));
        out.push_back(matrix::less(v, matrix::scalar(4, t)));
        out.push_back(matrix::where(matrix::less(matrix::arange(17, dtype::Int32), 8), v, matrix::scalar(1, t)));
        if (t != dtype::Bool) out.push_back(matrix::arange(1, 18, 1, t));
    }
    return out;
}

inline std::vector<matrix> run(const std::function<void(matrix&)>& invalidate,
                               const std::function<uint32_t(const matrix&)>& cpu_dims) {
    auto outputs = fixtures();
    // Reversed axes prevent collapsing, so each requested CPU specialization
    // is exercised with real strided views. A range itself is always 1D.
    for (uint32_t rank : {1u, 2u, 3u, 4u, 6u, 8u}) {
        std::vector<size_m> shape(rank, 2), order(rank);
        for (uint32_t i = 0; i < rank; ++i) order[i] = rank - i - 1;
        matrix input = (matrix::arange(0, 1u << rank, 1, dtype::Float) / 512.0f)
                           .reshape(shape).transpose(order);
        matrix cond = (input > 0.2f).transpose(order);
        std::vector<matrix> cases{
            matrix::arctan2(input, matrix::scalar(1.0f)), matrix::arcsin(input),
            matrix::floor(input), input > 0.1f, input < 0.3f,
            matrix::logical_and(cond, cond), matrix::where(cond, input, 7.0f),
            matrix::full(shape, input, dtype::Float)
        };
        for (const auto& value : cases)
            require(cpu_dims(value) == rank, "incorrect CPU dimension specialization");
        outputs.insert(outputs.end(), cases.begin(), cases.end());
        // + - * / on the same ranks: one strided and one contiguous operand, so nothing collapses.
        matrix other = input.transpose(order) + 1.0f;
        for (const matrix& value : {input + other, input - other, input * other, input / other}) outputs.push_back(value);
    }
    for (auto& out : outputs) {
        out.compile_cpu(); out.execute_cpu();
        std::vector<uint8_t> cpu(out.total_size * dtype_size(out.type));
        if (!cpu.empty()) memcpy(cpu.data(), out.buffer, cpu.size());
        void* storage = out.buffer;
        auto holds = out.refCount->load();
        out.clear_trace_checks(); out.compile_metal();
        auto wrapper = out.metalBuffer;
        out.execute_metal();
        require(out.buffer == storage && out.metalBuffer == wrapper, "EXECUTE changed output storage");
        require(out.refCount->load() == holds, "CPU -> Metal changed output refcount");
        if (is_floating(out.type)) {
            dispatch_type(out.type, out.buffer, [&](auto* got) {
                using T = std::decay_t<decltype(*got)>;
                for (size_t i = 0; i < out.total_size; ++i) {
                    T original; memcpy(&original, cpu.data() + i * sizeof(T), sizeof(T));
                    double a = double(original), b = double(got[i]);
                    if (!((std::isnan(a) && std::isnan(b)) || a == b || std::abs(a-b) <= 2e-5 * (1 + std::abs(a)))) {
                        fprintf(stderr, "index %zu CPU %.9g Metal %.9g\n", i, a, b);
                        require(false, "CPU/Metal values differ");
                    }
                }
            });
        } else require(cpu.empty() || memcmp(cpu.data(), out.buffer, cpu.size()) == 0, "integer/Bool CPU/Metal values differ");
        for (int pass = 0; pass < 3; ++pass) {
            out.clear_trace_checks(); out.execute_metal();
            require(out.buffer == storage && out.refCount->load() == holds, "rerun storage/refcount drift");
        }
    }
    // Fixtures above deliberately exercise each collapsed rank. Verify that
    // every op actually initialized the corresponding Metal specialization.
    for (int dim = 0; dim < 4; ++dim) {
        require(GlobalGPUManager.Arctan2Init[0][dim].load(), "arctan2 Metal specialization not used");
        require(GlobalGPUManager.ArcsinInit[0][dim].load(), "arcsin Metal specialization not used");
        require(GlobalGPUManager.FloorInit[0][dim].load(), "floor Metal specialization not used");
        require(GlobalGPUManager.GreaterInit[0][dim].load(), "greater Metal specialization not used");
        require(GlobalGPUManager.LessInit[0][dim].load(), "less Metal specialization not used");
        require(GlobalGPUManager.LogicalAndInit[7][dim].load(), "logical_and Metal specialization not used");
        require(GlobalGPUManager.WhereInit[0][dim].load(), "where Metal specialization not used");
        require(GlobalGPUManager.FullInit[0][dim].load(), "full Metal specialization not used");
    }
    require(GlobalGPUManager.ArangeInit[0].load(), "arange Metal kernel not used");
    auto throws = [](auto fn) {
        try { fn(); } catch (const std::exception&) { return; }
        throw std::runtime_error("Pointwise regression: invalid argument accepted");
    };
    throws([] { matrix::arange(0, 5, 0); });
    throws([] { matrix::arange(0, 5, std::numeric_limits<double>::infinity()); });
    throws([] { matrix::arange(0, 5, 1, dtype::Bool); });
    throws([] { matrix::arange(0, 1e20, 1); });
    throws([] { matrix::greater(matrix::zeros({2}), matrix::zeros({3})); });
    throws([] { matrix::where(matrix::zeros({4}), matrix::zeros({2}), matrix::zeros({3})); });
    throws([] { matrix::full({2}, matrix::zeros({3})); });
    // Operators cover matrix broadcasting, both scalar orders, and scalar promotion.
    matrix cmp = matrix::of<int>({0, 1, 2});
    matrix row = cmp.reshape(3, 1);
    matrix col = matrix::of<int>({1, 2}).reshape(1, 2);
    auto check_mask = [](matrix value, std::vector<bool> expected) {
        require(value.type == dtype::Bool && value.total_size == expected.size(), "comparison operator shape/dtype");
        for (int gpu = 0; gpu < 2; ++gpu) {
            if (gpu) { value.clear_trace_checks(); value.eval_metal(); }
            else value.eval_cpu();
            const bool* mask = static_cast<const bool*>(value.buffer);
            for (size_t i = 0; i < expected.size(); ++i)
                require(mask[i] == expected[i], "comparison operator value");
        }
    };
    check_mask(row > col, {false, false, false, false, true, false});
    check_mask(row < col, {true, true, false, true, false, false});
    check_mask(cmp > 1, {false, false, true});
    check_mask(cmp < 1, {true, false, false});
    check_mask(1 > cmp, {true, false, false});
    check_mask(1 < cmp, {false, false, true});
    check_mask(cmp < 1.5f, {true, true, false});
    check_mask(matrix::of<uint8_t>({0, 1, 255}) > -1, {true, true, true});
    check_mask(-1 < matrix::of<uint8_t>({0, 1, 255}), {true, true, true});
    // A sibling that still has a CPU-era handle must adopt the wrapper that
    // another instance built during Metal compilation before encoding output.
    {
        matrix original = matrix::floor(matrix::of<float>({1.25f, -1.25f}));
        original.eval_cpu();
        matrix sibling = original;
        original.clear_trace_checks();
        original.compile_metal();
        sibling.execute_metal();
        require(sibling.metalBuffer != nil, "sibling output missed Metal wrapper");
        const float* values = static_cast<const float*>(sibling.buffer);
        require(values[0] == 1.0f && values[1] == -2.0f, "sibling Metal output incorrect");
    }
    // Dirty leaves and shared dependencies must refresh without rebuilding or leaking.
    matrix leaf = matrix::leaf_scalar(1);
    matrix shared = matrix::arcsin(leaf / 2.0f);
    matrix result = matrix::where(matrix::greater(leaf, 0), shared + shared, matrix::scalar(-9.0f));
    result.eval_cpu();
    void* storage = result.buffer;
    auto count = leaf.refCount->load();
    for (int i = 0; i < 8; ++i) {
        *static_cast<float*>(leaf.buffer) = i % 2 ? -1.0f : 1.0f;
        leaf.mark_changed();
        invalidate(result);
        result.compile_metal(); result.execute_metal();
        float expected = i % 2 ? -9.0f : 2.0f * std::asin(.5f);
        require(std::abs(*static_cast<float*>(result.buffer) - expected) < 2e-5, "shared dependency stale");
        require(result.buffer == storage && leaf.refCount->load() == count, "leaf rerun storage/refcount drift");
    }
    printf("Pointwise ops: %zu fixtures, CPU/Metal, compile/execute, reruns, gradients and invalid inputs passed\n", outputs.size());
    return outputs;
}
}
