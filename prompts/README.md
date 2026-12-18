# Prompts

This project uses no prompt-based experiments: all four models are classifiers that are trained (n-gram SVM, Char-TF) or fine-tuned (AraBERT, CANINE) on MADAR, and no LLM is prompted or used as a judge. The folder is kept so the repository follows the course layout.

The text inputs that play the role of "templates" in experiment 03 are the French and English word lists used for code-switching augmentation; they are defined in `src/augmentation.py` (`FR_WORDS`, `EN_WORDS`).
