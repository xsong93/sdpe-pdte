//
// Created by xsong93 on 6/16/26.
//
#include "include/breakdown_common.h"
#include "include/v2i_decision_tree_CPC.h"

static constexpr const char* SCHEME = "OURS";


static void setSchemeParams(YatfheParameters& param) {
    param.n = 800;
    param.lweNoiseB = 15;
    param.torusBase = 32;
    param.setRadixBits(7);
    param.l = 4;
    param.lApprox = 3;
}

int main(int argc, char* argv[]) {
    BenchOptions opt;
    if (!parseArgs(argc, argv, SCHEME, opt)) return 1;

    YatfheParameters param{};
    setSchemeParams(param);
    applyOverrides(param, opt.overrides);
    initYatfhe(param);
    const auto level = param.lApprox;
    printParams(param);

    EvalKeys keys{param, level};
    auto& trlweKey = keys.trlweKey();

    const SetupCost setup = measureSetupCost(keys.bskMP, keys.ksk, param);
    printSetupCost(setup, keys.bskMP, keys.ksk, param, level);

    nlohmann::json results = nlohmann::json::array();

    for (const auto& path : opt.treePaths) {
        auto fd = loadForestFromJson(path);

        if (fd.nodes.empty() || fd.samples.empty()) {
            cerr << "Warning: no trees or samples in " << path << ", skipping.\n";
            continue;
        }

        auto& treeNodes = fd.nodes[0];
        const bool skipZero = opt.skipLeaves == "label";
        const int skippedLabel = skipZero ? skipLabel(treeNodes, true) : 0;
        const int nodeCount = static_cast<int>(treeNodes.size());
        const int nSamples = static_cast<int>(fd.samples.size());

        cout << "\n=== " << baseName(path)
             << "  depth=" << fd.maxDepth
             << "  nodes=" << nodeCount
             << "  samples=" << nSamples << " ===\n";

        nlohmann::json entry;
        entry["file"]= baseName(path);
        entry["dataset"]= fd.dataset;
        entry["maxDepth"]= fd.maxDepth;
        entry["nTrees"]= fd.nTrees;
        entry["nFeatures"] = fd.nFeatures;
        entry["nSamples"]= nSamples;

        DecisionTreeV2ICPC tree{nodeCount, fd.nFeatures, param};
        buildV2ITreeCPC(tree, treeNodes, param, skipZero);
        const size_t numPbs = tree.leafParentsIdx.size();
        const int threads = opt.numThreads;

        const size_t uploadBytes = ClientData{tree.featureCount, param}.bytes();
        const size_t downloadBytes = Tlwe{param.n}.bytes;

        for (int done = 0; numPbs != 0 && done < opt.warmupRotations;) {
            DecisionTreeV2ICPCHelper warmHelper{tree, param};
            ClientData warmCd{tree.featureCount, param};
            encClientValV2I(warmCd, fd.samples[0], trlweKey, param);
            expandRequestV2I(warmCd);
            rotV2ITreeCPC(warmHelper, tree, warmCd, param, threads);
            sumV2ITreePathCPC(warmHelper, tree, keys.ksk, param, threads);
            calV2ITreeCPC(warmHelper, keys.bskMP, param, threads);
            Tlwe warmRes{param.n};
            groupLeafV2ITreeCPC(warmRes, warmHelper, keys.ksk, param);
            done += static_cast<int>(warmHelper.pathSum.size());
        }

        double sumEncrypt = 0, sumExpand = 0, sumRot = 0, sumSum = 0, sumCal = 0, sumGroup = 0;
        double cpuExpand = 0, cpuRot = 0, cpuSum = 0, cpuCal = 0, cpuGroup = 0;
        int correct = 0;

        for (int si = 0; si < nSamples; ++si) {
            DecisionTreeV2ICPCHelper treeHelper{tree, param};
            ClientData cd{tree.featureCount, param};
            StageTime st = measureBoth([&]{ encClientValV2I(cd, fd.samples[si], trlweKey, param); });
            sumEncrypt += st.wallMs;
            st = measureBoth([&]{ expandRequestV2I(cd); });
            sumExpand += st.wallMs;
            cpuExpand += st.cpuMs;
            st = measureBoth([&]{ rotV2ITreeCPC(treeHelper, tree, cd, param, threads); });
            sumRot += st.wallMs;
            cpuRot += st.cpuMs;
            st = measureBoth([&]{ sumV2ITreePathCPC(treeHelper, tree, keys.ksk, param, threads); });
            sumSum += st.wallMs;
            cpuSum += st.cpuMs;

            st = measureBoth([&]{ calV2ITreeCPC(treeHelper, keys.bskMP, param, threads); });
            sumCal += st.wallMs;
            cpuCal += st.cpuMs;

            Tlwe res{param.n};
            if (numPbs != 0) {
                st = measureBoth([&]{ groupLeafV2ITreeCPC(res, treeHelper, keys.ksk, param); });
                sumGroup += st.wallMs;
                cpuGroup += st.cpuMs;
            }

            auto r = symDecTlweToInt(res, keys.tlweKey, param.torusBase);
            if (skipZero && r == 0) {
                r = skippedLabel;
            }
            if (r == fd.expected[si]) correct++;
            cout << "  [OURS] sample " << si << ": res=" << r
                 << "  expected=" << fd.expected[si] << "\n";
        }

        double avgExpand = sumExpand / nSamples;
        double avgRot = sumRot / nSamples;
        double avgSum = sumSum / nSamples;
        double avgCal = sumCal / nSamples;
        double avgGroup = sumGroup / nSamples;
        double accuracy = static_cast<double>(correct) / nSamples;
        double commUploadKB = static_cast<double>(uploadBytes) / 1024.0;
        double commDownloadKB = static_cast<double>(downloadBytes) / 1024.0;

        cout << "expandRequestV2I avg: " << avgExpand << " ms\n";
        cout << "rotV2ITreeCPC avg: " << avgRot << " ms\n";
        cout << "sumV2ITreePathCPC avg: " << avgSum << " ms\n";
        cout << "calV2ITreeValToIndex avg: " << avgCal << " ms\n";
        cout << "groupLeafV2ITreeCPC avg: " << avgGroup << " ms\n";
        cout << "OURS warmup: " << opt.warmupRotations << " untimed rotations per tree\n";
        cout << "OURS accuracy: " << correct << "/" << nSamples << " (" << accuracy * 100.0 << "%)\n";
        cout << "OURS comm upload: " << commUploadKB << " KB"
             << " download: " << commDownloadKB << " KB"
             << " total: " << commUploadKB + commDownloadKB << " KB\n";

        entry[SCHEME] = {
            {"nThreads", threads},
            {"warmup", opt.warmupRotations},
            {"skipLeaves", opt.skipLeaves},
            {"numPbs", numPbs},
            {"wrongLabels", nSamples - correct},
            {"clientEncrypt_ms", sumEncrypt / nSamples},
            {"expandRequest_ms", avgExpand},
            {"compareTree_ms", avgRot},
            {"sumPath_ms", avgSum},
            {"selectLeaf_ms", avgCal},
            {"groupLeaf_ms", avgGroup},
            {"total_ms", avgExpand + avgRot + avgSum + avgCal + avgGroup},
            {"expandRequest_cpu_ms", cpuExpand / nSamples},
            {"compareTree_cpu_ms", cpuRot / nSamples},
            {"sumPath_cpu_ms", cpuSum / nSamples},
            {"selectLeaf_cpu_ms", cpuCal / nSamples},
            {"groupLeaf_cpu_ms", cpuGroup / nSamples},
            {"total_cpu_ms", (cpuExpand + cpuRot + cpuSum + cpuCal + cpuGroup) / nSamples},
            {"accuracy", accuracy},
            {"commUpload_KB", commUploadKB},
            {"commDownload_KB", commDownloadKB},
            {"commTotal_KB", commUploadKB + commDownloadKB},
            {"setupUpload_MB", setup.totalMB()}
        };
        results.push_back(std::move(entry));
    }

    nlohmann::json output;
    output["scheme"] = SCHEME;
    output["setup"] = setupToJson(setup, keys.bskMP, keys.ksk, param, level);
    output["results"] = std::move(results);
    writeOutput(output, opt.jsonOutputPath);

    return 0;
}
