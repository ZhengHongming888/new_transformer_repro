# Style guide for the book "Build a Modern LLM From Scratch" (Hongming Zheng and Lisa Zheng)

Read this whole file before writing. You are writing chapters of a real, publishable textbook in English, typeset with
XeLaTeX. Audience: first-year Stanford CS/AI students (they know Python, basic linear algebra, derivatives and
probability; they have NOT seen PyTorch internals, Transformers or RL before). Tone: clear, precise, friendly, the
voice of a good textbook (think "Dive into Deep Learning" or Jurafsky & Martin): "we" build things together.

## What a chapter must be
- A coherent chapter with a clear story, NOT a concatenation or abstract of the source notes. Motivate each idea
  before formalising it, build intuition with a tiny worked example, then the math, then the code, then what we
  measured, then the pitfalls. Every section must earn its place.
- Source material: the markdown notes in `docs/english/` and the experiment logs in `result_logs/`, the experiment
  scripts in `experiments/` and the shared package `minigpt/`. Read them fully. Every number you print in the book
  (losses, accuracies, shapes, timings, parameter counts) MUST come from those files exactly. Never invent results.
  If you round, round faithfully. Prefer the most instructive numbers; you do not need to report every measurement.
- Length: about 2,600-3,400 words of prose per chapter plus figures, tables and code, so that each chapter compiles to
  roughly 7-10 pages (7in x 10in, 11pt). Run `./check.sh <chapter>` to see the page count. Stay within the budget.
- Structure of every chapter file:
  1. `\chapter{Title}\label{ch:xxx}` (labels are fixed, see below)
  2. a short opening paragraph (why this chapter matters, where it fits), then
     `\begin{objectives}\begin{itemize} ... 4-6 items ... \end{itemize}\end{objectives}`
  3. 4-7 `\section{}`s with `\subsection{}`s as needed
  4. `\section{Summary}` - a short bulleted recap (5-8 bullets)
  5. `\begin{chapterexercises} \item ... \end{chapterexercises}` with 5-8 exercises: a mix of pencil-and-paper
     (shapes, derivations, numbers) and coding/experiment exercises ("modify X in the companion code and predict...")
  6. answers go into a SEPARATE file `answers/<same file name>.tex`, written as
     `\section*{Chapter N: Title}` followed by `\begin{enumerate}[label=N.\arabic*]` with one concise answer per
     exercise (numbers, short derivations; for open coding exercises give the expected outcome / hints).
- Further reading: end the chapter (before Summary) with a short `\section{Further reading}` paragraph citing 3-6 key
  papers with `\citet{}`/`\citep{}` using keys from `refs.bib` (read it; only use existing keys; if a paper you need is
  missing, do not cite it).

## Wording rules (strict)
- Never mention the chat tool the notes came from, "the lesson", "the course", "the teacher's notes", "the user", or "phase N" of
  the notes. The book has chapters; the code has a companion repository. Refer to experiments as
  "the companion experiment \repofile{experiments/part4_phase2_moe/part4_exp02_moe.py}" when useful (sparingly).
- Where the source notes say "the lesson's code ...", in the book it is simply "a straightforward implementation" or
  "the textbook version" and the corrected version is "a more careful implementation".
- When the notes found a bug/pitfall in the naive code (there are many: off-by-one LR schedules, label shifts, missing
  detach, strict=False loading, etc.) present it as a `pitfall` box: what goes wrong, how we detected it, the fix.
- Use American English. Define every symbol at first use. Keep paragraphs short. Avoid hype words.
- Chinese text: the MiniMind data is Chinese. You may show short Chinese strings (XeLaTeX handles them) but always
  give an English gloss, e.g. 中国的首都是哪里？ ("What is the capital of China?").

## LaTeX conventions (the preamble is `preamble.tex`; read it)
- Boxes: `\begin{keyidea}[Optional title] ... \end{keyidea}`, `\begin{pitfall}[title]`, `\begin{experiment}[title]`
  (measured results from the companion code), `\begin{hardware}[title]` (GPU / Intel XPU execution notes; keep these
  short, at most 1-2 per chapter - the long hardware discussion lives in Appendix B, refer to it as
  `\cref{app:hardware}`).
- Code: `\begin{lstlisting}[caption={...},label={lst:xxx}] ... \end{lstlisting}` (Python, style is preset). Keep
  listings short (5-35 lines), runnable-looking PyTorch, taken from or faithful to `minigpt/` and the experiments.
  Plain text / shapes / pipelines: `\begin{lstlisting}[style=plain]`. Inline code: `\texttt{...}` (escape `_` as `\_`).
  Inside lstlisting use plain ASCII only (write `theta`, `x`, `->`); the only allowed non-ASCII characters are × and →.
  Never put Chinese inside lstlisting (put it in normal text instead).
- Shapes: `\shape{8, 512, 256}` prints [8, 512, 256] in typewriter. Math helpers: `\R \E \softmax \clip \sg \KL \dmodel`.
- Figures: at least 2 figures per chapter, ideally 3-4. Kinds (the second edition prefers (a) and (c) over (b)):
  (a) TikZ diagrams you draw (architecture, data flow, tensor shapes, masks, pipelines). Preset node styles:
      `blk`, `blkw`, `blkg`, `blkh`, `blkw2`, edge style `arr`, label style `lbl`. Keep them simple and robust;
      test-compile. Use `\begin{figure}[t]\centering ... \caption{...}\label{fig:xxx}\end{figure}`.
      Max width = \linewidth (about 5.25in). pgfplots is available for small plots of formulas.
  (b) existing experiment plots: `\includegraphics[width=\linewidth]{part4_exp02_moe.png}` (files in
      `docs/figures/`, the graphicspath is set; just use the file name). Write a caption that explains what to look at.
  (c) book-styled plots you draw from the logs / `docs/figures/*_hist.json` with your own script
      `book/figures_src/make_<chapter>.py` (run it with `/home/hongming/03_others/tools/.venv/bin/python`): width 6.3in,
      font 8.5pt, panel titles "(a) ...", legends below or inside, output `book/figures/<chapter>_<name>.png` at 200 dpi,
      included with `width=\linewidth`. Look at the PNG before using it. Numbers come from the logs only.
- Tables: booktabs (`\toprule \midrule \bottomrule`), `\small` inside the table environment if wide, captions above.
- Cross-references: `\cref{fig:...}`, `\cref{ch:...}`, `\cref{sec:...}`, `\cref{lst:...}`, `\cref{eq:...}`.
  Prefix your own labels with the chapter key to avoid clashes: `fig:moe-router`, `sec:moe-capacity`, `eq:moe-aux`.
- Equations: `equation`/`align` with `\label{eq:...}`; number only equations you refer to.

## Fixed chapter files and labels (use these for cross-references to other chapters)
Part I Foundations: ch01_tensors `ch:tensors` (Tokens, Embeddings and Linear Maps) | ch02_attention `ch:attention`
(Self-Attention) | ch03_minigpt `ch:minigpt` (The Transformer Block and MiniGPT) | ch04_training `ch:training`
(Training MiniGPT) | ch05_inference `ch:inference` (Generation and the KV Cache) | ch06_modern `ch:modern`
(A Modern Architecture: GQA, RoPE, RMSNorm, SwiGLU)
Part II Pretraining: ch07_data `ch:data` (Pretraining Data) | ch08_pretraining `ch:pretraining` (The Pretraining Loop)
Part III Instruction Tuning: ch09_sftdata `ch:sftdata` (Conversations, Chat Templates and Loss Masks) |
ch10_sfttrain `ch:sfttrain` (SFT Training and Chat Inference)
Part IV Efficiency and Scale: ch11_lora `ch:lora` (Low-Rank Adaptation) | ch12_moe `ch:moe` (Mixture of Experts) |
ch13_distill `ch:distill` (Knowledge Distillation) | ch14_benchmark `ch:benchmark` (One Project, Four Models)
Part V Alignment and Reasoning: ch15_dpo `ch:dpo` (Preference Alignment and DPO) | ch16_ppo `ch:ppo` (PPO) |
ch17_grpo `ch:grpo` (GRPO) | ch18_cispo `ch:cispo` (CISPO) | ch19_reasoning `ch:reasoning` (Training Reasoning Models)
Part V also gets ch20_integrate `ch:integrate` (One Pipeline for Alignment: Integration and Benchmark).
Part VI Toward Frontier Reasoning Models (new in the second edition): ch21_evolution `ch:evolution` (From MiniGPT to
DeepSeek and Qwen) | ch22_deepseek `ch:deepseek` (Multi-head Latent Attention and DeepSeekMoE) | ch23_r1 `ch:r1`
(DeepSeek-R1-Style Reasoning Training) | ch24_hybrid `ch:hybrid` (Gated DeltaNet and Hybrid Attention) |
ch25_moescale `ch:moescale` (Mixture of Experts at Scale) | ch26_mtp `ch:mtp` (Multi-Token Prediction and Speculative
Decoding) | ch27_posttrain `ch:posttrain` (Reasoning Post-training Across Architectures).
Appendices: `app:repro` (Reproducing the experiments), `app:hardware` (How the computation maps to GPUs and XPUs),
`app:answers` (Answers to exercises).

The running model of the book: MiniGPT / ModernGPT, vocab 6,400 (MiniMind tokenizer), d_model 256, 4 layers, 8 query
heads, 2 KV heads (GQA), head dim 32, SwiGLU d_ff 1024, RoPE, RMSNorm, tied embedding, max length 512, 5.44 M
parameters; trained on CPU (PyTorch 2.5.1) in a Docker container. Pretrained in Ch. 8, fine-tuned in Ch. 10.

## Checking your work
- `cd book && ./check.sh ch12_moe` compiles your chapter alone (with your answers file) and prints LaTeX errors,
  the number of overfull boxes and the page count. Fix every error. Keep overfull boxes near zero (rephrase, use
  `\small`, break long `\texttt`). Undefined references to OTHER chapters (ch:xxx) are expected in the standalone
  check; undefined labels of your own chapter are not.
- Do not edit `preamble.tex`, `main.tex`, `refs.bib`, other chapters or anything outside `book/chapters/<yours>` and
  `book/answers/<yours>`. If you think the preamble needs something, say so in your final message instead.
