# Code for "Ensemble spread is not uncertainty: horizon-aware adaptive conformal inference ..."

Reproduces every table and figure in the manuscript (about 5 min on a 2-core CPU, no GPU).

    pip install numpy scipy pandas scikit-learn matplotlib
    mkdir -p ../data && cd ../data
    for f in ETTh1 ETTh2 ETTm1; do curl -LO https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/$f.csv; done
    cd ../code
    python mtesn.py --data_dir ../data --out ../results   # all experiments -> results/results.json
    python figs.py                                        # figures 2-4 + shift statistics
    node build_docx.js                                    # manuscript (npm i docx)

SHA-256 of the data files used:
    f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066  ETTh1.csv
    a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b  ETTh2.csv
    6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e  ETTm1.csv
