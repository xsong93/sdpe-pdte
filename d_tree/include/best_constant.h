#ifndef BEST_CONSTANT_H
#define BEST_CONSTANT_H

#include "v2i_decision_tree.h"

#include <cstdlib>
#include <map>
#include <utility>
#include <vector>

inline int bestConstant(const std::vector<Node>& tree, const bool perParent, const bool allowUnshifted = true) {
    // GBDT can keep the original scores. Classification must choose a leaf label.
    std::map<int, int> saved;
    if (allowUnshifted) {
        saved[0] = 0;
    }
    for (const auto& node : tree) {
        const bool left = node.leftChild == -1;
        const bool right = node.rightChild == -1;
        // A mixed pair saves no PBS, but both labels still participate in ties.
        const bool pair = perParent && left && right;
        if (left) {
            saved[node.leafValueLeft] += !pair || node.leafValueLeft == node.leafValueRight;
        }
        if (right) {
            saved[node.leafValueRight] += !pair;
        }
    }

    const auto priority = [](const int value) {
        return std::make_pair(std::abs(static_cast<long long>(value)), value);
    };
    int best = saved.empty() ? 0 : saved.begin()->first;
    for (const auto& [value, count] : saved) {
        if (count > saved.at(best) || (count == saved.at(best) && priority(value) < priority(best))) {
            best = value;
        }
    }
    return best;
}

#endif // BEST_CONSTANT_H
