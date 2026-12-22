// Standalone Objective-C++ test: when a device can't run an op for a dtype it throws, and evaluating the
// same matrix on the other device must then give the right answer, not skip the op as already evaluated.
// Runs every op for every dtype, both ways round. Link against the matrix standalone target.
// Pass -v to list which ops each device can't run.
#include "matrix.h"
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>

using Make = std::function<matrix()>;

static bool evaluates(matrix& m, bool metal) {
    try { if (metal) m.eval_metal(); else m.eval_cpu(); } catch (const std::exception&) { return false; }
    return true;
}

static std::string bytes(const matrix& m) {
    matrix packed = matrix::contiguous(m, true);
    packed.eval_cpu();
    return std::string((const char*)packed.buffer, packed.total_size * dtype_size(packed.type));
}

int main(int argc, char** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const bool verbose = argc > 1 && !strcmp(argv[1], "-v");
    const char* dtype_names[] = {"Float", "Float16", "UInt8", "Int32", "Int16", "UInt32", "UInt16", "Bool", "Int8", "Complex64", "BFloat16", "Int64", "UInt64"};
    int failed = 0, retried = 0;

    for (int t = 0; t < kNumDtypes; t++) @autoreleasepool {
        const dtype type = (dtype)t;
        auto values = [&](std::initializer_list<size_m> shape, int start) {
            int n = 1;
            for (size_m s : shape) n *= s;
            matrix m = matrix::arange(start, start + n, 1, dtype::Float).astype(type).reshape(std::vector<size_m>(shape));
            m.eval_cpu();
            return m;
        };
        matrix x = values({4, 6}, 1), y = values({4, 6}, 2), v = values({4, 3}, 1), sq = values({6, 4}, 1), one = values({1}, 1);
        matrix signal = values({1, 8, 1}, 1), taps = values({1, 3, 1}, 1), image = values({1, 8, 8, 1}, 1), taps2 = values({1, 3, 3, 1}, 1);
        matrix cond = matrix::arange(0, 24, 1, dtype::Float).reshape(4, 6) > 11.0f, idx = matrix::of<int>({2, 0});
        cond.eval_cpu();

        const std::vector<std::pair<const char*, Make>> ops = {
            {"add", [&] { return x + y; }}, {"subtract", [&] { return x - y; }}, {"multiply", [&] { return x * y; }}, {"divide", [&] { return x / y; }},
            {"stack", [&] { return matrix::stack({x, y}, 0); }}, {"concat", [&] { return matrix::concat({x, y}, 1); }},
            {"slice_assign", [&] { return x.slice_assign(R(1, 3), 0, y.slice(R(0, 2), 0)); }},
            {"sum axis 0", [&] { return x.sum(0); }}, {"sum axis 1", [&] { return x.sum(1); }}, {"sum all", [&] { return x.sum(); }},
            {"max axis 0", [&] { return x.max(0); }}, {"max axis 1", [&] { return x.max(1); }}, {"max all", [&] { return x.max(); }},
            {"min axis 0", [&] { return x.min(0); }}, {"min axis 1", [&] { return x.min(1); }}, {"min all", [&] { return x.min(); }},
            {"argmax", [&] { return x.argmax(1); }}, {"argmin", [&] { return x.argmin(1); }}, {"mean", [&] { return x.mean(1); }},
            {"maximum", [&] { return matrix::max(x, y); }}, {"minimum", [&] { return matrix::min(x, y); }}, {"equal", [&] { return matrix::equal(x, y); }},
            {"greater", [&] { return x > y; }}, {"less", [&] { return x < y; }}, {"logical_and", [&] { return matrix::logical_and(x, y); }},
            {"where", [&] { return matrix::where(cond, x, y); }}, {"C", [&] { return matrix::C(x, one); }},
            {"pad", [&] { return x.pad(1, 1, 1, one); }}, {"clamp", [&] { return x.clamp(2, 5); }}, {"abs", [&] { return matrix::abs(x); }},
            {"log", [&] { return matrix::log(x); }}, {"sin", [&] { return matrix::sin(x); }}, {"cos", [&] { return matrix::cos(x); }},
            {"tan", [&] { return matrix::tan(x); }}, {"tanh", [&] { return matrix::tanh(x); }}, {"sqrt", [&] { return matrix::sqrt(x); }},
            {"exp", [&] { return matrix::exp(x); }}, {"floor", [&] { return matrix::floor(x); }}, {"arcsin", [&] { return matrix::arcsin(x); }},
            {"arctan2", [&] { return matrix::arctan2(x, y); }}, {"cross", [&] { return matrix::cross(v, v + v); }},
            {"gemm", [&] { return x.dot(sq); }}, {"dot", [&] { return x.dot(sq, false, false); }},
            {"take", [&] { return x.take(idx, 0); }}, {"scatter", [&] { return matrix::scatter(x, idx, y.slice(R(0, 2), 0), 0, ScatterMode::ADD); }},
            {"conv1d", [&] { return matrix::conv1d(signal, taps); }}, {"conv2d", [&] { return matrix::conv2d(image, taps2); }},
            {"resample", [&] { return matrix::resample(image, {1, 4, 4, 1}, ResampleMode::Nearest); }},
            {"reshape", [&] { return x.T().reshape(3, 8); }}, {"contiguous", [&] { return matrix::contiguous(x.T()); }},
            {"astype", [&] { return x.astype(type == dtype::Float ? dtype::Int32 : dtype::Float); }},
            {"full", [&] { return matrix::full({4, 6}, one); }}, {"arange", [&] { return matrix::arange(0, 6, 1, type); }},
            {"zeros", [&] { return matrix::zeros({4, 6}, type); }}, {"ones", [&] { return matrix::ones({4, 6}, type); }},
            {"complex", [&] { return matrix::complex(x, y); }}, {"real", [&] { return matrix::contiguous(matrix::real(x)); }},
        };

        for (auto& [name, make] : ops) for (bool metal_first : {true, false}) @autoreleasepool {
            matrix m, clean;
            try { m = make(); clean = make(); } catch (const std::exception&) { continue; }   // refused when built
            if (evaluates(m, metal_first)) continue;
            if (!evaluates(clean, !metal_first)) continue;                                      // neither device can
            retried++;
            const bool ok = evaluates(m, !metal_first) && bytes(m) == bytes(clean);
            if (!ok) failed++;
            if (!ok || verbose) printf("%s %s %s: %s throws, then %s\n", ok ? "ok  " : "FAIL", name, dtype_names[t],
                                       metal_first ? "Metal" : "CPU", metal_first ? "CPU" : "Metal");
        }
    }

    // A failing op inside a larger graph and inside compiled functions. The compiled function's next call
    // must not see values the failed one left behind.
    auto check = [&](const char* name, matrix m, long long want) {
        retried++;
        const bool threw = !evaluates(m, true), ok = threw && evaluates(m, false) && ((long long*)m.buffer)[0] == want;
        if (!ok) { failed++; printf("FAIL %s: want %lld\n", name, want); }
    };
    matrix a = matrix::full({4, 6}, 2, dtype::Int64), b = matrix::full({4, 6}, 5, dtype::Int64);
    a.eval_cpu(); b.eval_cpu();
    check("sum inside a graph", (a + a).sum(0) + a.sum(0), 24);
    auto one = matrix::jit_graph_gpu([](matrix m) { return (m + m).sum(0); }, a);
    auto many = matrix::multi_jit_graph_gpu([](std::vector<matrix> m) { return std::vector<matrix>{(m[0] + m[1]).sum(0), m[0] + m[1]}; }, {a, a});
    check("jit", one(a), 16);
    check("jit, next call", one(b), 40);
    check("multi_jit", many({a, a})[0], 16);
    check("multi_jit, next call", many({b, b})[0], 40);
    // The failing op in the middle, with shared nodes below it. Deep enough to hang if each parent re-walked them.
    auto middle = matrix::jit_graph_gpu([](matrix m) {
        matrix d = m;
        for (int i = 0; i < 40; i++) d = matrix::max(d, d);
        return (d + d).sum(0) + d.sum(0);
    }, a);
    auto middle_many = matrix::multi_jit_graph_gpu([](std::vector<matrix> m) { return std::vector<matrix>{(m[0] + m[0]).sum(0) + m[0].sum(0)}; }, {a});
    check("jit, op in the middle", middle(a), 24);
    check("jit, op in the middle, next call", middle(b), 60);
    check("multi_jit, op in the middle", middle_many({a})[0], 24);
    check("multi_jit, op in the middle, next call", middle_many({b})[0], 60);
    matrix skipped = middle(b);   // straight to the CPU after a failed Metal call on other input
    { matrix bad = middle(a); evaluates(bad, true); }
    retried++;
    if (!evaluates(skipped, false) || ((long long*)skipped.buffer)[0] != 60) { failed++; printf("FAIL jit, op in the middle, on the CPU after a failed call\n"); }
    matrix skipped_many = middle_many({b})[0];
    { matrix bad = middle_many({a})[0]; evaluates(bad, true); }
    retried++;
    if (!evaluates(skipped_many, false) || ((long long*)skipped_many.buffer)[0] != 60) { failed++; printf("FAIL multi_jit, op in the middle, on the CPU after a failed call\n"); }

    matrix after = one(b);   // straight to the CPU after a failed Metal call
    { matrix bad = one(a); evaluates(bad, true); }
    retried++;
    if (!evaluates(after, false) || ((long long*)after.buffer)[0] != 40) { failed++; printf("FAIL jit on the CPU after a failed call\n"); }

    if (failed) { printf("%d of %d retries failed\n", failed, retried); return 1; }
    printf("retry on the other device: %d passed\n", retried);
} return 0; }
