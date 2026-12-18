"""
Baseline method: CSP + shrinkage LDA.

Fixed a-priori settings (8-30 Hz, 0.5-2.5 s, 6 CSP components) - nothing is
tuned, so this stays a clean baseline for FBCSP and later methods to beat.

Run:
  python csp_lda.py                      # command line
  from csp_lda import main; main()       # notebook / Colab
"""
from evaluation import run_all, save_results

import mne
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

mne.set_log_level("ERROR")   # silence per-fold rank messages

METHOD = "CSP+LDA"
N_COMPONENTS = 6             # 3 filter pairs


def make_csp_lda():
    """CSP (log-variance features) -> shrinkage LDA, unfitted."""
    return Pipeline([
        ("csp", CSP(n_components=N_COMPONENTS, log=True, norm_trace=False)),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def main():
    folds = run_all(make_csp_lda, METHOD)
    save_results(folds, METHOD)
    return folds


if __name__ == "__main__":
    main()