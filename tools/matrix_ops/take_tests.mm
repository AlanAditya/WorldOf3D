// Standalone Objective-C++ tests for matrix::take with negative indices: each one must name the same
// slot as the non-negative index it wraps to, on the CPU and on Metal.
// Link against the matrix standalone target.
#include "matrix.h"
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>

static int failures = 0;

static void check_same(const std::string& name, const std::function<matrix()>& got, const std::function<matrix()>& want) {
    for (bool metal : {false, true}) @autoreleasepool {
        matrix g = matrix::contiguous(got(), true), w = matrix::contiguous(want(), true);
        if (metal) g.eval_metal(); else g.eval_cpu();
        w.eval_cpu();
        if (g.total_size == w.total_size && !memcmp(g.buffer, w.buffer, w.total_size * dtype_size(w.type))) continue;
        printf("FAIL %s on %s\n", name.c_str(), metal ? "Metal" : "CPU");
        failures++;
    }
}

int main() { @autoreleasepool {
    matrix neg = matrix::of<int>({-1, 0, -3, 2, -2, -1}), pos = matrix::of<int>({2, 0, 0, 2, 1, 2});

    // Every source rank and axis, packed (row copies) and transposed (element by element), with a
    // 1D and a 2D index: output ranks 1 to 5.
    for (int rank = 1; rank <= 4; rank++) for (int axis = 0; axis < rank; axis++) {
        std::vector<size_m> shape(rank, 3), reversed(rank);
        int n = 1;
        for (int i = 0; i < rank; i++) { reversed[i] = rank - 1 - i; n *= 3; }
        matrix x = matrix::arange(0, n, 1, dtype::Float).reshape(shape), t = x.transpose(reversed);
        const std::string at = "rank " + std::to_string(rank) + " axis " + std::to_string(axis);
        check_same(at + " 1D index", [&] { return x.take(neg, axis); }, [&] { return x.take(pos, axis); });
        check_same(at + " 2D index", [&] { return x.take(neg.reshape(2, 3), axis); }, [&] { return x.take(pos.reshape(2, 3), axis); });
        check_same(at + " transposed", [&] { return t.take(neg, axis); }, [&] { return t.take(pos, axis); });
        check_same(at + " transposed, 2D index", [&] { return t.take(neg.reshape(2, 3), axis); }, [&] { return t.take(pos.reshape(2, 3), axis); });
    }

    matrix x = matrix::arange(0, 600, 1, dtype::Float).reshape(200, 3);
    for (dtype type : {dtype::Int8, dtype::Int16, dtype::Int32, dtype::Int64})
        check_same("index dtype " + std::to_string((int)type), [&] { return x.take(matrix::of<int>({-1, -100}).astype(type), 0); },
                   [&] { return x.take(matrix::of<int>({199, 100}), 0); });
    // Above the signed range of its own width, an unsigned index is still a plain position.
    check_same("uint8 index 199", [&] { return x.take(matrix::of<int>({199, 128}).astype(dtype::UInt8), 0); },
               [&] { return x.take(matrix::of<int>({199, 128}), 0); });

    // Gradients: take's own, and scatter's with respect to its updates (a take of the same indices).
    matrix w = matrix::arange(0, 9, 1, dtype::Float).reshape(3, 3), two = matrix::arange(1, 7, 1, dtype::Float).reshape(2, 3);
    auto take_loss = [&](matrix idx) { return matrix::grad([=](matrix p) { return (p.take(idx, 0) * two).sum(); })(w); };
    auto scatter_loss = [&](matrix idx) { return matrix::grad([=](matrix p) { return (matrix::scatter(w, idx, p, 0) * w).sum(); })(two); };
    check_same("grad of take", [&] { return take_loss(matrix::of<int>({-1, -3})); }, [&] { return take_loss(matrix::of<int>({2, 0})); });
    check_same("grad of scatter", [&] { return scatter_loss(matrix::of<int>({-1, -3})); }, [&] { return scatter_loss(matrix::of<int>({2, 0})); });

    if (failures) { printf("%d failed\n", failures); return 1; }
    puts("take: negative indices passed on CPU and Metal");
} return 0; }
