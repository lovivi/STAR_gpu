// Fast generator for realistic 500,000 PE150 tumor benchmark dataset on 32MB genome (2 chromosomes + GTF + fusions)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static inline char rc_base(char c) {
    switch (c) { case 'A': return 'T'; case 'C': return 'G'; case 'G': return 'C'; case 'T': return 'A'; default: return 'N'; }
}

static std::string rev_comp(const std::string& s) {
    std::string r(s.size(), 'N');
    for (size_t i = 0; i < s.size(); ++i) r[i] = rc_base(s[s.size() - 1 - i]);
    return r;
}

int main(int argc, char** argv) {
    std::string dir = (argc > 1) ? argv[1] : "/Volumes/nvme2t/project/gpubio/mac_metal/build/e2e_32mb_bench";
    uint32_t n_pairs = (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : 500000;
    std::string star_bin = (argc > 3) ? argv[3] : "/Volumes/nvme2t/project/gpubio/mac_metal/build/STAR_vanilla_2.7.11b";

    std::system(("mkdir -p " + dir + "/idx").c_str());
    std::string fa_path = dir + "/ref_32mb_2chr.fa";
    std::string gtf_path = dir + "/genes_32mb.gtf";
    std::string fq1_path = dir + "/tumor_500k_R1.fq";
    std::string fq2_path = dir + "/tumor_500k_R2.fq";

    const size_t chr_len = 16000000ULL; // 16 MB x 2 chromosomes = 32 MB (~376 MiB index >> 28 MiB SLC!)
    std::mt19937_64 rng(20261205ULL);
    const char bases[4] = {'A', 'C', 'G', 'T'};

    std::string chr[2];
    for (int c = 0; c < 2; ++c) {
        chr[c].resize(chr_len);
        for (size_t i = 0; i < chr_len; ++i) chr[c][i] = bases[rng() & 3ULL];
        // Add realistic N-blocks & tandem repeats
        for (size_t blk = 100000; blk < chr_len - 100000; blk += 2000000) {
            for (size_t j = 0; j < 200; ++j) chr[c][blk + j] = 'N';
            const char* motif = "ACGTAGCTAGCTACGT";
            for (size_t rep = 0; rep < 80; ++rep) {
                std::memcpy(&chr[c][blk + 1000 + rep * 16], motif, 16);
            }
        }
    }

    // Create 400 multi-exon genes distributed across the entire 32 MB (so reads hit random DRAM addresses across 270 MB SA!)
    struct Gene {
        int c;
        char strand;
        std::vector<std::pair<size_t, size_t>> exons;
        std::string mrna;
    };
    std::vector<Gene> genes;
    genes.reserve(400);
    std::ofstream gtf(gtf_path);

    for (int g = 0; g < 400; ++g) {
        Gene gm;
        gm.c = g % 2;
        gm.strand = (g % 3 == 0) ? '-' : '+';
        size_t base = 50000 + (g / 2) * 78000;
        gm.exons = {
            {base,         base + 500},
            {base + 4000,  base + 4450},
            {base + 9500,  base + 10000},
            {base + 16000, base + 16700}
        };
        for (size_t e = 0; e + 1 < gm.exons.size(); ++e) {
            size_t is = gm.exons[e].second;
            size_t ie = gm.exons[e + 1].first;
            if (gm.strand == '+') {
                chr[gm.c][is] = 'G'; chr[gm.c][is + 1] = 'T';
                chr[gm.c][ie - 2] = 'A'; chr[gm.c][ie - 1] = 'G';
            } else {
                chr[gm.c][is] = 'C'; chr[gm.c][is + 1] = 'T';
                chr[gm.c][ie - 2] = 'A'; chr[gm.c][ie - 1] = 'C';
            }
        }
        std::string raw;
        std::string cname = (gm.c == 0) ? "chr21_sim" : "chr22_sim";
        std::string gid = "G" + std::to_string(g + 1);
        std::string tid = "T" + std::to_string(g + 1);
        for (auto& ex : gm.exons) {
            raw += chr[gm.c].substr(ex.first, ex.second - ex.first);
            gtf << cname << "\tsim\texon\t" << (ex.first + 1) << "\t" << ex.second
                << "\t.\t" << gm.strand << "\t.\tgene_id \"" << gid << "\"; transcript_id \"" << tid << "\";\n";
        }
        gm.mrna = (gm.strand == '+') ? raw : rev_comp(raw);
        genes.push_back(std::move(gm));
    }
    gtf.close();

    std::ifstream check_sa(dir + "/idx/SA");
    if (!check_sa.good()) {
        std::printf("Writing 32 MB 2-chr FASTA and building STAR 2.7.11b index with 400 genes...\n");
        std::ofstream fa(fa_path);
        for (int c = 0; c < 2; ++c) {
            fa << (c == 0 ? ">chr21_sim\n" : ">chr22_sim\n");
            for (size_t p = 0; p < chr_len; p += 80) {
                fa.write(&chr[c][p], std::min<size_t>(80, chr_len - p));
                fa << '\n';
            }
        }
        fa.close();
        std::system("rm -rf /tmp/star_e2e32_idx_tmp");
        std::string cmd = star_bin + " --runMode genomeGenerate --runThreadN 10 --outTmpDir /tmp/star_e2e32_idx_tmp"
                        + " --genomeDir " + dir + "/idx --genomeFastaFiles " + fa_path
                        + " --sjdbGTFfile " + gtf_path + " --sjdbOverhang 149 --genomeSAindexNbases 12 > "
                        + dir + "/idx_build.log 2>&1";
        if (std::system(cmd.c_str()) != 0) {
            std::fprintf(stderr, "Index build failed!\n");
            return 1;
        }
        std::system("rm -rf /tmp/star_e2e32_idx_tmp");
    }

    // Build 4 oncogenic chr21-chr22 fusion transcripts
    std::vector<std::string> fusions;
    for (int f = 0; f < 4; ++f) {
        const auto& gA = genes[f * 40];
        const auto& gB = genes[f * 40 + 21];
        std::string ftx = chr[gA.c].substr(gA.exons[0].first, 500)
                        + chr[gA.c].substr(gA.exons[1].first, 450)
                        + chr[gB.c].substr(gB.exons[2].first, 500)
                        + chr[gB.c].substr(gB.exons[3].first, 700);
        fusions.push_back(ftx);
    }

    std::ifstream check_fq(fq1_path);
    if (!check_fq.good()) {
        std::printf("Generating %u realistic tumor PE150 read pairs...\n", n_pairs);
        FILE* f1 = std::fopen(fq1_path.c_str(), "wb");
        FILE* f2 = std::fopen(fq2_path.c_str(), "wb");
        std::vector<char> b1(1 << 20), b2(1 << 20);
        std::setvbuf(f1, b1.data(), _IOFBF, b1.size());
        std::setvbuf(f2, b2.data(), _IOFBF, b2.size());

        std::string qual(150, 'I');
        for (uint32_t i = 0; i < n_pairs; ++i) {
            std::string frag;
            uint32_t m = i % 20;
            if (m < 14) {
                // 70% spliced & exonic mRNA reads across all 400 genes (includes exact & 1-SNV reads)
                const auto& gm = genes[rng() % genes.size()];
                size_t ins = 210 + (rng() % 140);
                size_t pos = rng() % (gm.mrna.size() - ins);
                frag = gm.mrna.substr(pos, ins);
                if (m == 12 || m == 13) frag[rng() % ins] = bases[rng() & 3ULL]; // somatic SNV
            } else if (m < 16) {
                // 10% short-insert FFPE overlapping reads (insert 165-220bp -> triggers peOverlapNbasesMin)
                const auto& gm = genes[rng() % genes.size()];
                size_t ins = 165 + (rng() % 55);
                size_t pos = rng() % (gm.mrna.size() - ins);
                frag = gm.mrna.substr(pos, ins);
            } else if (m == 16) {
                // 5% oncogenic chr21-chr22 chimeric fusion reads (junction at 950)
                const auto& ftx = fusions[rng() % fusions.size()];
                size_t ins = 190 + (rng() % 80);
                size_t pos = (950 > ins - 30) ? (950 - (ins - 30) + (rng() % (ins - 60))) : 0;
                frag = ftx.substr(pos, ins);
            } else {
                // 15% intronic/intergenic genomic DNA contamination with SNVs / Indels
                int c = rng() & 1;
                size_t pos = 5000 + (rng() % (chr_len - 10000));
                frag = chr[c].substr(pos, 270);
                frag[50] = bases[rng() & 3ULL];
                if (m == 19) { frag.erase(90, 2); frag += "GT"; }
            }
            if (rng() & 1ULL) frag = rev_comp(frag);
            std::string r1 = frag.substr(0, 150);
            std::string r2 = rev_comp(frag.substr(frag.size() - 150, 150));

            std::fprintf(f1, "@R_%u/1\n%s\n+\n%s\n", i, r1.c_str(), qual.c_str());
            std::fprintf(f2, "@R_%u/2\n%s\n+\n%s\n", i, r2.c_str(), qual.c_str());
        }
        std::fclose(f1);
        std::fclose(f2);
    }
    std::printf("Dataset ready at %s (%u PE150 pairs)\n", dir.c_str(), n_pairs);
    return 0;
}
