# Tugas 05 – Transfer Learning untuk Klasifikasi Citra dengan Data Terbatas

**Mata Kuliah:** Deep Learning (Sesi 05 – Advanced CNNs and Transfer Learning)  
**Nama:** Kevin Aditya Pratama  
**NIM:** 2802572845

Repositori ini berisi notebook eksperimen, log metrik mentah, dan visualisasi untuk studi perbandingan strategi pelatihan CNN pada skenario data terbatas: training from scratch, feature extraction, progressive fine-tuning, uji kontrol data augmentation, dan arsitektur pembanding EfficientNet-B0.

## Struktur Repositori

```
.
├── notebooks/
│   └── Tugas05_TransferLearning.ipynb   # notebook lengkap (sudah dieksekusi, seluruh output tersimpan)
├── logs/
│   ├── B1_scratch.json                  # log per epoch + metrik akhir tiap kondisi
│   ├── B2_feature_extraction.json
│   ├── B3_finetune_aug.json
│   ├── B4_finetune_noaug.json
│   ├── B5_efficientnet_b0.json
│   ├── summary.csv                      # ringkasan metrik B1–B5
│   ├── tabel_konsolidasi.csv            # tabel konsolidasi untuk laporan (C1)
│   ├── failures_B5.csv                  # daftar citra test yang salah diprediksi model terbaik (C3)
│   └── split_indices.json               # indeks split train/val/test (bukti reproduksibilitas & tanpa data leakage)
├── report/
│   └── Laporan_Tugas05.pdf              # laporan analisis Bagian C (C1–C5) + AI Disclosure Statement
├── figures/
│   ├── loss_curves_B1_B2_B3.png         # kurva training vs validation loss (C1)
│   ├── B4_augmentation_gap.png          # generalization gap dengan/tanpa augmentasi (C2)
│   ├── confusion_matrix_B5.png          # confusion matrix model terbaik (C3)
│   ├── failure_analysis_B5.png          # 8 sampel misklasifikasi (C3)
│   └── gradcam_B2_vs_B3.png             # Grad-CAM layer4 sebelum vs sesudah fine-tuning (C5)
├── requirements.txt
└── README.md
```

## Dataset

Oxford-IIIT Pet (diunduh otomatis melalui `torchvision.datasets.OxfordIIITPet`). Split bawaan `trainval` dan `test` digabung, lalu diambil subset 10 kelas:

- **Kucing:** Abyssinian, Bengal, Birman, Ragdoll, Russian Blue
- **Anjing:** American Pit Bull Terrier, Staffordshire Bull Terrier, Beagle, Pug, Samoyed

Total 1.987 citra dibagi secara stratified 70/15/15: **1.390 train, 298 validation, 299 test**.

## Protokol Eksperimen

| Komponen | Pengaturan |
|---|---|
| Input | 224 × 224, normalisasi ImageNet |
| Batch size / Optimizer / Loss | 32 / AdamW (weight decay 0,01) / CrossEntropyLoss |
| Early stopping | validation loss, patience 5, bobot terbaik dipulihkan |
| Max epoch | 40 (B1), 30 (lainnya) |
| Augmentasi (train) | RandomResizedCrop(224, scale 0,8–1,0), HorizontalFlip, Rotation 15°, ColorJitter (brightness & contrast 0,2) |
| Val/Test | Resize 256 + CenterCrop 224 (tanpa augmentasi) |
| Seed | 42 (Python, NumPy, PyTorch, cuDNN deterministic) |
| Hardware | Google Colab, GPU Tesla T4, PyTorch 2.11 |

## Ringkasan Hasil

| Kode | Strategi | Trainable Params | LR | Epoch Terbaik (Total) | Waktu | Val Acc | Test Macro F1 |
|---|---|---|---|---|---|---|---|
| B1 | ResNet-18 from scratch | 11.181.642 | 1e-3 | 10 (15) | 222,9 s | 0,4933 | 0,4591 |
| B2 | ResNet-18 feature extraction | 5.130 | fc: 1e-3 | 22 (27) | 382,9 s | 0,9027 | 0,8885 |
| B3 | ResNet-18 fine-tuning layer4 + fc | 8.398.858 | layer4: 1e-4; fc: 1e-3 | 2 (7) | 100,7 s | 0,8960 | 0,9029 |
| B4 | B3 tanpa augmentasi | 8.398.858 | layer4: 1e-4; fc: 1e-3 | 2 (7) | 67,2 s | 0,9195 | 0,9045 |
| B5 | EfficientNet-B0 fine-tuning | 3.168.550 | features[6:]: 1e-4; classifier: 1e-3 | 6 (11) | 156,6 s | **0,9396** | **0,9363** |

Seluruh angka bersumber dari `logs/summary.csv` dan `logs/B*.json`.

## Cara Menjalankan

1. Buka `notebooks/Tugas05_TransferLearning.ipynb` di Google Colab.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Jalankan **Runtime → Run all**. Notebook akan meminta izin mount Google Drive; log, checkpoint, dan gambar disimpan ke `MyDrive/Tugas05_DL/`.
4. Dataset diunduh otomatis (±800 MB). Total waktu eksekusi ±20–30 menit di GPU T4.

Untuk menjalankan di luar Colab, instal dependensi dengan `pip install -r requirements.txt`, lalu hapus cell `drive.mount` dan ubah `PROJECT_DIR` ke folder lokal.

## Catatan

- File checkpoint model (`.pt`) tidak disertakan karena ukurannya besar; checkpoint dapat dibuat ulang dengan menjalankan notebook.
- Hasil dapat direproduksi: eksekusi ulang notebook dengan seed 42 menghasilkan metrik yang identik.
