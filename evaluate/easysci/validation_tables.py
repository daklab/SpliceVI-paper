"""Shared helper functions for the EasySci validation tables (ds_validation.tsv of validate_ds_junctions.py):
entered_share, read by transfer_by_pair_group.py, Figure 4 and the ledger."""
import pandas as pd


def entered_share(table: pd.DataFrame, measure: str = "sign_agree") -> pd.DataFrame:
    """Per row of ds_validation.tsv (one pair and FDR level), the DS junctions that enter validation,
    LeafCutter-testable and -untestable together (column entered), and the share of them with a measure (column share:
    sign_agree, or confirmed for those validated at 0.1), the two groups' shares weighted by their numbers (NaN when
    none enters)."""
    testable, untestable = table.testable_n_checkable.fillna(0), table.untestable_n_checkable.fillna(0)
    entered = testable + untestable
    weighted = (table[f"testable_{measure}"].fillna(0) * testable
                + table[f"untestable_{measure}"].fillna(0) * untestable)
    return pd.DataFrame({"entered": entered, "share": weighted / entered.where(entered > 0)})
