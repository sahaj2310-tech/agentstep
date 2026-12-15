"""Write Paper/IEEE_Access/references.tex in order of first citation.

Each entry below was checked against Crossref, arXiv, the ACL Anthology, PMLR,
or the venue's own site. The order of the bibliography is taken from the
\\citation lines of main.aux, so references are numbered in the order in which
they are first cited. Run after one LaTeX pass, then run LaTeX twice more.

    python experiments/make_refs.py
"""
from __future__ import annotations

import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(os.path.dirname(HERE), "Paper", "IEEE_Access")

ICLR = r"in \textit{Proc. Int. Conf. Learn. Represent. (ICLR)}"
NEURIPS = r"in \textit{Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)}"

REFS = {
    "yao2023react":
        r"S. Yao \textit{et al.}, ``ReAct: Synergizing reasoning and acting in language models,'' " + ICLR + ", 2023.",
    "yang2024sweagent":
        r"J. Yang \textit{et al.}, ``SWE-agent: Agent-computer interfaces enable automated software engineering,'' "
        + NEURIPS + r", vol. 37, 2024, pp. 50528-50652, doi: \href{https://doi.org/10.52202/079017-1601}{10.52202/079017-1601}.",
    "wang2025openhands":
        r"X. Wang \textit{et al.}, ``OpenHands: An open platform for AI software developers as generalist agents,'' "
        + ICLR + ", 2025.",
    "jimenez2024swebench":
        r"C. E. Jimenez \textit{et al.}, ``SWE-bench: Can language models resolve real-world GitHub issues?'' "
        + ICLR + ", 2024.",
    "hou2024llm4se":
        r"X. Hou \textit{et al.}, ``Large language models for software engineering: A systematic literature review,'' "
        r"\textit{ACM Trans. Softw. Eng. Methodol.}, vol. 33, no. 8, Art. no. 220, Nov. 2024, "
        r"doi: \href{https://doi.org/10.1145/3695988}{10.1145/3695988}.",
    "wang2024agentsurvey":
        r"L. Wang \textit{et al.}, ``A survey on large language model based autonomous agents,'' "
        r"\textit{Front. Comput. Sci.}, vol. 18, no. 6, 2024, Art. no. 186345, "
        r"doi: \href{https://doi.org/10.1007/s11704-024-40231-1}{10.1007/s11704-024-40231-1}.",
    "ye2026speculative":
        r"N. Ye, A. Ahuja, G. Liargkovas, Y. Lu, K. Kaffes, and T. Peng, ``Speculative actions: A lossless framework "
        r"for faster AI agents,'' " + ICLR + ", 2026.",
    "sui2026parallelizing":
        r"Y. Sui \textit{et al.}, ``Parallelizing tool execution and LLM generation for low-latency agent serving,'' "
        r"2026, \textit{arXiv:2603.18897}.",
    "ji2026speculate":
        r"J. Ji \textit{et al.}, ``Speculate while you reason: Teaching agents to predict their next tool call via "
        r"joint agent-speculator RL,'' 2026, \textit{arXiv:2607.25816}.",
    "ruan2024toolemu":
        r"Y. Ruan \textit{et al.}, ``Identifying the risks of LM agents with an LM-emulated sandbox,'' " + ICLR + ", 2024.",
    "sogaard2021random":
        r"A. S{\o}gaard, S. Ebert, J. Bastings, and K. Filippova, ``We need to talk about random splits,'' in "
        r"\textit{Proc. 16th Conf. Eur. Chapter Assoc. Comput. Linguistics (EACL)}, 2021, pp. 1823-1832, "
        r"doi: \href{https://doi.org/10.18653/v1/2021.eacl-main.156}{10.18653/v1/2021.eacl-main.156}.",
    "elangovan2021memorization":
        r"A. Elangovan, J. He, and K. Verspoor, ``Memorization vs. generalization: Quantifying data leakage in NLP "
        r"performance evaluation,'' in \textit{Proc. 16th Conf. Eur. Chapter Assoc. Comput. Linguistics (EACL)}, "
        r"2021, pp. 1325-1335, doi: \href{https://doi.org/10.18653/v1/2021.eacl-main.113}{10.18653/v1/2021.eacl-main.113}.",
    "kapoor2023leakage":
        r"S. Kapoor and A. Narayanan, ``Leakage and the reproducibility crisis in machine-learning-based science,'' "
        r"\textit{Patterns}, vol. 4, no. 9, Sep. 2023, Art. no. 100804, "
        r"doi: \href{https://doi.org/10.1016/j.patter.2023.100804}{10.1016/j.patter.2023.100804}.",
    "weytjens2022leakage":
        r"H. Weytjens and J. De Weerdt, ``Creating unbiased public benchmark datasets with data leakage prevention "
        r"for predictive process monitoring,'' in \textit{Business Process Management Workshops} (Lecture Notes in "
        r"Business Information Processing), vol. 436. Cham, Switzerland: Springer, 2022, pp. 18-29, "
        r"doi: \href{https://doi.org/10.1007/978-3-030-94343-1_2}{10.1007/978-3-030-94343-1\_2}.",
    "badertdinov2025swerebench":
        r"I. Badertdinov \textit{et al.}, ``SWE-rebench: An automated pipeline for task collection and decontaminated "
        r"evaluation of software engineering agents,'' " + NEURIPS + r", vol. 38, 2025, pp. 26420-26466, "
        r"doi: \href{https://doi.org/10.52202/085713-0788}{10.52202/085713-0788}.",
    "schick2023toolformer":
        r"T. Schick \textit{et al.}, ``Toolformer: Language models can teach themselves to use tools,'' " + NEURIPS
        + r", vol. 36, 2023, pp. 68539-68551, doi: \href{https://doi.org/10.52202/075280-2997}{10.52202/075280-2997}.",
    "wang2024codeact":
        r"X. Wang \textit{et al.}, ``Executable code actions elicit better LLM agents,'' in \textit{Proc. 41st Int. "
        r"Conf. Mach. Learn. (ICML)}, vol. 235, 2024, pp. 50208-50232.",
    "majgaonkar2025understanding":
        r"O. Majgaonkar, Z. Fei, X. Li, F. Sarro, and H. Ye, ``Understanding code agent behaviour: An empirical study "
        r"of success and failure trajectories,'' 2025, \textit{arXiv:2511.00197}.",
    "bouzenia2025understanding":
        r"I. Bouzenia and M. Pradel, ``Understanding software engineering agents: A study of thought-action-result "
        r"trajectories,'' in \textit{Proc. 40th IEEE/ACM Int. Conf. Automated Softw. Eng. (ASE)}, 2025, "
        r"pp. 2846-2857, doi: \href{https://doi.org/10.1109/ASE63991.2025.00234}{10.1109/ASE63991.2025.00234}.",
    "deng2023mind2web":
        r"X. Deng \textit{et al.}, ``Mind2Web: Towards a generalist agent for the web,'' " + NEURIPS
        + r", vol. 36, 2023, pp. 28091-28114, doi: \href{https://doi.org/10.52202/075280-1220}{10.52202/075280-1220}.",
    "patil2024gorilla":
        r"S. G. Patil, T. Zhang, X. Wang, and J. E. Gonzalez, ``Gorilla: Large language model connected with "
        r"massive APIs,'' " + NEURIPS + r", vol. 37, 2024, pp. 126544-126565, "
        r"doi: \href{https://doi.org/10.52202/079017-4020}{10.52202/079017-4020}.",
    "li2023apibank":
        r"M. Li \textit{et al.}, ``API-Bank: A comprehensive benchmark for tool-augmented LLMs,'' in \textit{Proc. "
        r"Conf. Empirical Methods Natural Lang. Process. (EMNLP)}, 2023, pp. 3102-3116, "
        r"doi: \href{https://doi.org/10.18653/v1/2023.emnlp-main.187}{10.18653/v1/2023.emnlp-main.187}.",
    "ramamaneiro2023ppm":
        r"E. Rama-Maneiro, J. C. Vidal, and M. Lama, ``Deep learning for predictive business process monitoring: "
        r"Review and benchmark,'' \textit{IEEE Trans. Services Comput.}, vol. 16, no. 1, pp. 739-756, 2023, "
        r"doi: \href{https://doi.org/10.1109/TSC.2021.3139807}{10.1109/TSC.2021.3139807}.",
    "wang2021sessionsurvey":
        r"S. Wang, L. Cao, Y. Wang, Q. Z. Sheng, M. A. Orgun, and D. Lian, ``A survey on session-based recommender "
        r"systems,'' \textit{ACM Comput. Surv.}, vol. 54, no. 7, pp. 1-38, Sep. 2022, "
        r"doi: \href{https://doi.org/10.1145/3465401}{10.1145/3465401}.",
    "zhang2021wrench":
        r"J. Zhang \textit{et al.}, ``WRENCH: A comprehensive benchmark for weak supervision,'' in \textit{Proc. "
        r"Neural Inf. Process. Syst. Track Datasets Benchmarks}, 2021.",
    "baker2022vpt":
        r"B. Baker \textit{et al.}, ``Video PreTraining (VPT): Learning to act by watching unlabeled online videos,'' "
        + NEURIPS + r", vol. 35, 2022, pp. 24639-24654, "
        r"doi: \href{https://doi.org/10.52202/068431-1789}{10.52202/068431-1789}.",
    "conneau2020xlmr":
        r"A. Conneau \textit{et al.}, ``Unsupervised cross-lingual representation learning at scale,'' in "
        r"\textit{Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL)}, 2020, pp. 8440-8451, "
        r"doi: \href{https://doi.org/10.18653/v1/2020.acl-main.747}{10.18653/v1/2020.acl-main.747}.",
    "mielke2021tokenization":
        r"S. J. Mielke \textit{et al.}, ``Between words and characters: A brief history of open-vocabulary modeling "
        r"and tokenization in NLP,'' 2021, \textit{arXiv:2112.10508}.",
    "abdaoui2020load":
        r"A. Abdaoui, C. Pradel, and G. Sigel, ``Load what you need: Smaller versions of multilingual BERT,'' in "
        r"\textit{Proc. SustaiNLP: Workshop Simple Efficient Natural Lang. Process.}, 2020, pp. 119-123, "
        r"doi: \href{https://doi.org/10.18653/v1/2020.sustainlp-1.16}{10.18653/v1/2020.sustainlp-1.16}.",
    "yang2022textpruner":
        r"Z. Yang, Y. Cui, and Z. Chen, ``TextPruner: A model pruning toolkit for pre-trained language models,'' in "
        r"\textit{Proc. 60th Annu. Meeting Assoc. Comput. Linguistics: Syst. Demonstrations}, 2022, pp. 35-43, "
        r"doi: \href{https://doi.org/10.18653/v1/2022.acl-demo.4}{10.18653/v1/2022.acl-demo.4}.",
    "ushio2023trimming":
        r"A. Ushio, Y. Zhou, and J. Camacho-Collados, ``Efficient multilingual language model compression through "
        r"vocabulary trimming,'' in \textit{Findings Assoc. Comput. Linguistics: EMNLP}, 2023, pp. 14725-14739, "
        r"doi: \href{https://doi.org/10.18653/v1/2023.findings-emnlp.981}{10.18653/v1/2023.findings-emnlp.981}.",
    "treviso2023efficient":
        r"M. Treviso \textit{et al.}, ``Efficient methods for natural language processing: A survey,'' "
        r"\textit{Trans. Assoc. Comput. Linguistics}, vol. 11, pp. 826-860, 2023, "
        r"doi: \href{https://doi.org/10.1162/tacl_a_00577}{10.1162/tacl\_a\_00577}.",
    "geirhos2020shortcut":
        r"R. Geirhos \textit{et al.}, ``Shortcut learning in deep neural networks,'' \textit{Nature Mach. Intell.}, "
        r"vol. 2, no. 11, pp. 665-673, Nov. 2020, "
        r"doi: \href{https://doi.org/10.1038/s42256-020-00257-z}{10.1038/s42256-020-00257-z}.",
    "liu2024synthetic":
        r"R. Liu \textit{et al.}, ``Best practices and lessons learned on synthetic data,'' in \textit{Proc. 1st "
        r"Conf. Lang. Model. (COLM)}, 2024.",
    "paleyes2022challenges":
        r"A. Paleyes, R.-G. Urma, and N. D. Lawrence, ``Challenges in deploying machine learning: A survey of case "
        r"studies,'' \textit{ACM Comput. Surv.}, vol. 55, no. 6, Art. no. 114, Jul. 2023, "
        r"doi: \href{https://doi.org/10.1145/3533378}{10.1145/3533378}.",
    "kreuzberger2023mlops":
        r"D. Kreuzberger, N. K{\"u}hl, and S. Hirschl, ``Machine learning operations (MLOps): Overview, definition, "
        r"and architecture,'' \textit{IEEE Access}, vol. 11, pp. 31866-31879, 2023, "
        r"doi: \href{https://doi.org/10.1109/ACCESS.2023.3262138}{10.1109/ACCESS.2023.3262138}.",
    "yang2025qwen3":
        r"A. Yang \textit{et al.}, ``Qwen3 technical report,'' 2025, \textit{arXiv:2505.09388}.",
    "hui2024qwen25coder":
        r"B. Hui \textit{et al.}, ``Qwen2.5-Coder technical report,'' 2024, \textit{arXiv:2409.12186}.",
    "mosbach2021stability":
        r"M. Mosbach, M. Andriushchenko, and D. Klakow, ``On the stability of fine-tuning BERT: Misconceptions, "
        r"explanations, and strong baselines,'' " + ICLR + ", 2021.",
    "grinsztajn2022tree":
        r"L. Grinsztajn, E. Oyallon, and G. Varoquaux, ``Why do tree-based models still outperform deep learning on "
        r"typical tabular data?'' " + NEURIPS + r", vol. 35, 2022, pp. 507-520, "
        r"doi: \href{https://doi.org/10.52202/068431-0037}{10.52202/068431-0037}.",
    "desai2020calibration":
        r"S. Desai and G. Durrett, ``Calibration of pre-trained transformers,'' in \textit{Proc. Conf. Empirical "
        r"Methods Natural Lang. Process. (EMNLP)}, 2020, pp. 295-302, "
        r"doi: \href{https://doi.org/10.18653/v1/2020.emnlp-main.21}{10.18653/v1/2020.emnlp-main.21}.",
    "plaud2024hierarchical":
        r"R. Plaud, M. Labeau, A. Saillenfest, and T. Bonald, ``Revisiting hierarchical text classification: "
        r"Inference and metrics,'' in \textit{Proc. 28th Conf. Comput. Natural Lang. Learn. (CoNLL)}, 2024, "
        r"pp. 231-242, doi: \href{https://doi.org/10.18653/v1/2024.conll-1.18}{10.18653/v1/2024.conll-1.18}.",
}


def main():
    aux = os.path.join(PAPER, "main.aux")
    order = []
    if os.path.exists(aux):
        for line in io.open(aux, encoding="utf-8", errors="replace"):
            m = re.match(r"\\citation\{(.*)\}", line.strip())
            if m:
                for k in m.group(1).split(","):
                    k = k.strip()
                    if k and k not in order:
                        order.append(k)
    missing = [k for k in order if k not in REFS]
    unused = [k for k in REFS if k not in order]
    keys = [k for k in order if k in REFS] or list(REFS)
    with io.open(os.path.join(PAPER, "references.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("%% Generated by experiments/make_refs.py in order of first citation.\n")
        f.write("\\begin{thebibliography}{00}\n\n")
        for k in keys:
            # DOIs are printed as plain text; the template does not load hyperref
            text = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", REFS[k])
            f.write("\\bibitem{%s} %s\n\n" % (k, text))
        f.write("\\end{thebibliography}\n")
    print("%d cited, %d written; missing entries: %s; never cited: %s"
          % (len(order), len(keys), missing or "none", unused or "none"))
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
