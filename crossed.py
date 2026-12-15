"""Add just the two missing optimizer/rate pairs to the original trainer."""

import train

EXTRA = {
    "sgd_0001": ["SGD", 0.0001],
    "adamw_01": ["AdamW", 0.01],
}

if __name__ == "__main__":
    # This process uses the original common settings and training function.
    # The main settings file and four-way selection remain unchanged.
    train.SETTINGS["runs"] = EXTRA
    train.main()
