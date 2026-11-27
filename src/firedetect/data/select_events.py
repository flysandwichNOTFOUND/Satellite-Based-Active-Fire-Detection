"""Select Western-US fire events and assign them to train/val/test.

Use the official TS-SatFire event splits so whole fire events stay in one
partition (prevents leakage and matches the U-Net benchmark).
"""

WESTERN_STATES = {"WA", "OR", "CA", "NV", "ID", "MT", "WY", "UT", "CO", "AZ", "NM"}


def main() -> None:
    raise NotImplementedError("TODO: read official split lists + event metadata")


if __name__ == "__main__":
    main()
