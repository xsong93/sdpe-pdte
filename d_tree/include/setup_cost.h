//
// Sizes of the evaluation keys, which the client sends once.
//
#ifndef SETUP_COST_H
#define SETUP_COST_H

#include "yatfhe/bootstrapping.h"
#include "yatfhe/keyswitching.h"
#include "yatfhe/tlwe.h"
#include "yatfhe/trgsw.h"
#include "yatfhe/trlwe.h"
#include "yatfhe/yatfhe_parameters.h"

#include <iostream>
#include <nlohmann/json.hpp>

inline size_t trlweWords(const Trlwe& c) {
    return static_cast<size_t>(c.k + 1) * c.N;
}

inline size_t trgswMPWords(const TrgswMP& g) {
    size_t w = 0;
    for (const auto& row : g.c) {
        for (const auto& c : row) {
            w += trlweWords(c);
        }
    }
    for (const auto& c : g.cPrime) {
        w += trlweWords(c);
    }
    return w;
}

inline size_t bskWords(const BootstrappingKeyMP& bsk) {
    size_t w = 0;
    for (const auto& row : bsk.bsk) {
        for (const auto& g : row) {
            w += trgswMPWords(g);
        }
    }
    return w;
}

inline size_t kskWords(const TlweKeySwitchingKey& ksk) {
    size_t w = 0;
    for (const auto& row : ksk.decomposedKsk) {
        for (const auto& t : row) {
            w += static_cast<size_t>(t.n) + 1;
        }
    }
    return w;
}

inline size_t packedBytes(const size_t words, const int bits) {
    return (words * static_cast<size_t>(bits) + 7) / 8;
}

struct SetupCost {
    double bskMB{}, kskMB{};
    double bskPackedMB{}, kskPackedMB{};
    double totalMB() const { return bskMB + kskMB; }
    double totalPackedMB() const { return bskPackedMB + kskPackedMB; }
};

inline SetupCost measureSetupCost(const BootstrappingKeyMP& bsk, const TlweKeySwitchingKey& ksk,
                                  const YatfheParameters& param) {
    constexpr double MB = 1024.0 * 1024.0;
    const size_t bskW = bskWords(bsk);
    const size_t kskW = kskWords(ksk);
    return SetupCost {
        static_cast<double>(bskW * sizeof(Torus)) / MB,
        static_cast<double>(kskW * sizeof(LweTorus)) / MB,
        static_cast<double>(packedBytes(bskW, param.torusBits)) / MB,
        static_cast<double>(packedBytes(kskW, param.qLweBits)) / MB
    };
}

inline void printSetupCost(const SetupCost& sc, const BootstrappingKeyMP& bsk, const TlweKeySwitchingKey& ksk,
                           const YatfheParameters& param, const int level) {
    cout << "\n--- Setup upload (one-time key material) ---\n"
         << "  BSK  (" << bsk.n << " x " << bsk.bsk[0].size() << " TRGSW, l=" << level << "): "
         << sc.bskMB << " MB stored, " << sc.bskPackedMB << " MB packed@" << param.torusBits << "b\n"
         << "  KSK  (" << ksk.nCurrKey << " x " << ksk.level << " TLWE, n=" << ksk.nTargetKey << "): "
         << sc.kskMB << " MB stored, " << sc.kskPackedMB << " MB packed@" << param.qLweBits << "b\n"
         << "  total: " << sc.totalMB() << " MB stored, " << sc.totalPackedMB() << " MB packed\n";
}

inline nlohmann::json setupToJson(const SetupCost& sc, const BootstrappingKeyMP& bsk, const TlweKeySwitchingKey& ksk,
                                  const YatfheParameters& param, const int level) {
    return {
        {"bsk_MB", sc.bskMB},
        {"ksk_MB", sc.kskMB},
        {"total_MB", sc.totalMB()},
        {"bsk_packed_MB", sc.bskPackedMB},
        {"ksk_packed_MB", sc.kskPackedMB},
        {"total_packed_MB", sc.totalPackedMB()},
        {"bskCount", bsk.n},
        {"bskLevel", level},
        {"kskRows", ksk.nCurrKey},
        {"kskLevel", ksk.level},
        {"torusBits", param.torusBits},
        {"qLweBits", param.qLweBits},
        {"n", param.n},
        {"N", param.N},
        {"k", param.k},
        {"torusBase", param.torusBase},
        {"radixBits", param.radixBits},
        {"l", param.l},
        {"lApprox", param.lApprox},
        {"lweNoiseB", param.lweNoiseB},
        {"rlweNoiseB", param.rlweNoiseB}
    };
}

#endif // SETUP_COST_H
