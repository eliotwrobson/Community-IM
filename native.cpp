// The parts of the experiments that are too slow in Python.
//
// 1. Influence Maximization via Martingales (IMM) for the independent cascade model.
//
// Y. Tang, Y. Shi, and X. Xiao. "Influence Maximization in Near-Linear Time: A
// Martingale Approach." SIGMOD 2015.
//
// The final seeds are selected using newly generated reverse reachable (RR) sets,
// since the analysis of the original algorithm has an error if they are reused. See
// W. Chen. "An Issue in the Martingale Analysis of the Influence Maximization
// Algorithm IMM." CSoNet 2018.
//
// 2. The community-based diffusion degree used by Community-IM++.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

namespace {

// xoshiro256++ by D. Blackman and S. Vigna (public domain).
struct Rng {
    uint64_t s[4];

    explicit Rng(uint64_t seed) {
        for (auto &x : s) {  // splitmix64
            uint64_t z = (seed += 0x9e3779b97f4a7c15);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
            x = z ^ (z >> 31);
        }
    }

    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    uint64_t next() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    double uniform() { return (next() >> 11) * 0x1.0p-53; }
};

struct RRSets {
    // Incoming edges of v are at positions starts[v] to starts[v + 1].
    const int64_t n;
    const int64_t *starts;
    const int32_t *sources;
    const double *probs;
    Rng rng;

    std::vector<int32_t> nodes;  // Concatenation of all RR sets.
    std::vector<int64_t> offsets{0};
    std::vector<int64_t> seen;
    int64_t stamp = 0;

    int64_t size() const { return static_cast<int64_t>(offsets.size()) - 1; }

    void clear() {
        nodes.clear();
        offsets.assign(1, 0);
    }

    void generate(int64_t target) {
        while (size() < target) {
            ++stamp;
            size_t head = nodes.size();
            const auto root = static_cast<int32_t>(rng.uniform() * n);
            nodes.push_back(root);
            seen[root] = stamp;

            while (head < nodes.size()) {
                const int32_t v = nodes[head++];
                for (int64_t e = starts[v]; e < starts[v + 1]; ++e) {
                    const int32_t u = sources[e];
                    if (seen[u] != stamp && rng.uniform() < probs[e]) {
                        seen[u] = stamp;
                        nodes.push_back(u);
                    }
                }
            }
            offsets.push_back(static_cast<int64_t>(nodes.size()));
        }
    }

    // Greedy maximum coverage. Returns the fraction of RR sets that are covered.
    double select(int64_t k, int32_t *seeds) const {
        std::vector<int64_t> count(n + 1, 0);
        for (int32_t v : nodes) ++count[v];

        // For each node, the RR sets that contain it.
        std::vector<int64_t> index(n + 1, 0);
        for (int64_t v = 0; v < n; ++v) index[v + 1] = index[v] + count[v];
        std::vector<int64_t> position(index.begin(), index.end() - 1);
        std::vector<int32_t> members(nodes.size());
        for (int64_t i = 0; i < size(); ++i)
            for (int64_t j = offsets[i]; j < offsets[i + 1]; ++j)
                members[position[nodes[j]]++] = static_cast<int32_t>(i);

        // Entries may be outdated, but are always upper bounds.
        std::priority_queue<std::pair<int64_t, int32_t>> queue;
        for (int64_t v = 0; v < n; ++v) queue.emplace(count[v], static_cast<int32_t>(v));

        std::vector<char> covered(size(), 0);
        int64_t total = 0;
        for (int64_t i = 0; i < k;) {
            const auto [value, v] = queue.top();
            queue.pop();
            if (value != count[v]) {
                queue.emplace(count[v], v);
                continue;
            }

            seeds[i++] = v;
            total += value;
            for (int64_t j = index[v]; j < index[v + 1]; ++j) {
                const int32_t set = members[j];
                if (covered[set]) continue;
                covered[set] = 1;
                for (int64_t l = offsets[set]; l < offsets[set + 1]; ++l)
                    --count[nodes[l]];
            }
        }
        return static_cast<double>(total) / size();
    }
};

}  // namespace

// Writes k seeds, which are a (1 - 1/e - epsilon)-approximation with probability at
// least 1 - 1/n. Returns the number of RR sets used to select them.
extern "C" int64_t imm(int64_t n, const int64_t *starts, const int32_t *sources,
                       const double *probs, int64_t k, double epsilon, uint64_t seed,
                       int32_t *seeds) {
    RRSets sets{n, starts, sources, probs, Rng(seed), {}};
    sets.seen.assign(n, 0);

    const double log_n = std::log(n);
    const double log_binomial =
        std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0);
    // Union bound over both phases, for a total failure probability of 1/n.
    const double l = 1 + std::log(2) / log_n;

    // Phase 1: find a lower bound for the optimal influence.
    const double eps = std::sqrt(2) * epsilon;
    const double lambda = (2 + 2 * eps / 3) *
                          (log_binomial + l * log_n + std::log(std::log2(n))) * n /
                          (eps * eps);
    double lower_bound = std::max<double>(1, k);
    for (int i = 1; i < std::log2(n); ++i) {
        const double x = n / std::pow(2, i);
        sets.generate(static_cast<int64_t>(std::ceil(lambda / x)));
        const double estimate = n * sets.select(k, seeds);
        if (estimate >= (1 + eps) * x) {
            lower_bound = std::max(lower_bound, estimate / (1 + eps));
            break;
        }
    }

    // Phase 2: select the seeds using enough new RR sets.
    const double ratio = 1 - std::exp(-1);
    const double alpha = std::sqrt(l * log_n + std::log(2));
    const double beta =
        std::sqrt(ratio * (log_binomial + l * log_n + std::log(2)));
    const double required = 2 * n * std::pow(ratio * alpha + beta, 2) /
                            (epsilon * epsilon * lower_bound);
    sets.clear();
    sets.generate(static_cast<int64_t>(std::ceil(required)));
    sets.select(k, seeds);
    return sets.size();
}

// Writes the expected number of nodes outside of the community of v which are reached
// from v by paths with at most two edges, whose nodes after v are all outside of the
// community of v. Outgoing edges of v are at positions starts[v] to starts[v + 1].
extern "C" void diffusion_degrees(int64_t n, const int64_t *starts,
                                  const int32_t *targets, const double *probs,
                                  const int32_t *community, double *result) {
    std::vector<double> not_reached(n, 1.0);
    std::vector<char> is_touched(n, 0);
    std::vector<int32_t> touched;

    const auto add_path = [&](int32_t u, double prob) {
        if (!is_touched[u]) {
            is_touched[u] = 1;
            touched.push_back(u);
        }
        not_reached[u] *= 1.0 - prob;
    };

    for (int64_t v = 0; v < n; ++v) {
        for (int64_t e = starts[v]; e < starts[v + 1]; ++e) {
            const int32_t w = targets[e];
            if (community[w] == community[v]) continue;
            add_path(w, probs[e]);
            for (int64_t f = starts[w]; f < starts[w + 1]; ++f)
                if (community[targets[f]] != community[v])
                    add_path(targets[f], probs[e] * probs[f]);
        }

        result[v] = 0.0;
        for (int32_t u : touched) {
            result[v] += 1.0 - not_reached[u];
            not_reached[u] = 1.0;
            is_touched[u] = 0;
        }
        touched.clear();
    }
}
