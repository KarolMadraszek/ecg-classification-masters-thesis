from pathlib import Path
import pandas as pd

base_dir = Path(__file__).resolve().parent.parent
sciezka_csv = base_dir / 'data' / 'raw' / "mp_omp" / "filename_lr_diagnostic_superclass.csv"

df = pd.read_csv(
    sciezka_csv,
    sep=";",
    header=None,
    names=["ecg_id", "raw_labels"],
    dtype=str,
)

df = df[~df["ecg_id"].str.contains("filename|ecg_id", case=False, na=False)]

df["ecg_id"] = df["ecg_id"].str.strip()
df["raw_labels"] = df["raw_labels"].fillna("").str.strip()

print(f"Liczba wszystkich rekordów przed filtracją: {len(df)}")

df_filtered = df[df["raw_labels"] != ""].copy()
df_filtered.reset_index(drop=True, inplace=True)

print(f"Liczba rekordów po usunięciu pustych diagnoz: {len(df_filtered)}")
print(f"Odrzucono pustych rekordów: {len(df) - len(df_filtered)}")

klasy = ["NORM", "MI", "STTC", "CD", "HYP"]

df_filtered["label_list"] = df_filtered["raw_labels"].apply(
    lambda x: [k.strip() for k in x.split("|") if k.strip() != ""]
)

for klasa in klasy:
    df_filtered[klasa] = df_filtered["label_list"].apply(
        lambda lista: 1 if klasa in lista else 0
    )

df_final = df_filtered[["ecg_id"] + klasy]

print("\nPrzykładowe zakodowane rekordy:")
print(df_final.head(10))

print("\nPodsumowanie liczebności poszczególnych klas po filtracji:")
print(df_final[klasy].sum())

df_final.to_csv(base_dir / "data" / "processed" / "etykiety_multilabel_clean.csv", index=False)
print("\nZapisano czyste etykiety do pliku: etykiety_multilabel_clean.csv")