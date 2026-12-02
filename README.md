# Real-Time AI Hand Tracking Interactive Effects

Aplikasi interaktif berbasis Python 3.11 yang mendeteksi gerakan tangan secara real-time melalui webcam menggunakan **MediaPipe HandLandmarker**, **OpenCV**, dan **NumPy**, serta menampilkan efek visual neon dan partikel langsung di atas video webcam.

## Fitur Utama

### 1. Gesture Detection & Visual Effects
- **Dua Jari Terbuka (Index + Middle)** → **Storm & Rain Effect**
  - Hujan badai multi-layer dinamis dengan angin, kilau cahaya, percikan ripple, serta **petir bercabang** dan kilatan cahaya langit.
- **Two-Hand Heart (🫶 Dua Tangan Membentuk Hati)** → **Red Love Burst**
  - Partikel hati berwarna **merah menyala** yang muncul sangat banyak memenuhi seluruh layar hingga ke tepi layar bersama kilauan cahaya hangat.
- **Mengepal (Fist)** → **Club Disco Mode**
  - Suasana pesta club malam dengan **bola disko berputar**, **lampu laser tajam berwarna-warni**, beat pulse, dan bokeh cahaya.
- **Metal / Rock On (Telunjuk + Kelingking Terbuka)** → **New Year Fireworks Effect**
  - Kembang api malam Tahun Baru yang sangat meriah dengan roket peluncur, beragam pola ledakan warna-warni (merah, biru, ungu, kuning, hijau, emas, cyan, magenta), percikan jatuh alami, serta teks neon `"ROCK ON!"`.

### 2. Visual Hand Tracking & Futuristic HUD
- Kerangka tangan neon modern (kombinasi cyan & electric blue dengan efek glow dan ring pada ujung jari).
- Adaptive **One-Euro Filter** untuk menghaluskan getaran landmark tanpa terasa lambat.
- Stabilisasi temporal & cooldown agar efek tidak berkedip saat perpindahan gesture.
- HUD futuristik minimalis: indikator gesture aktif, FPS real-time, status kamera, pesan `"Show Your Hand"` saat tangan tidak terdeteksi, serta layar diagnostik jika webcam tidak tersedia.

## Struktur Project

```text
c:\hand-tracking\
├── main.py                        # Entry point CLI aplikasi
├── requirements.txt               # Daftar dependency Python
├── README.md                      # Panduan penggunaan project
├── models/
│   └── hand_landmarker.task       # Model MediaPipe HandLandmarker
├── src/
│   ├── __init__.py
│   ├── config.py                  # Konfigurasi kamera, tracker, gesture, UI, dan palette
│   ├── camera.py                  # Manajemen webcam, mirror, FPS, dan error handling
│   ├── hand_tracker.py            # MediaPipe HandLandmarker + One-Euro smoothing
│   ├── gesture_recognizer.py      # Klasifikasi geometris 4 gesture + stabilisasi temporal
│   ├── renderer.py                # Rendering kerangka tangan neon & HUD futuristik
│   ├── app.py                     # Main loop aplikasi
│   └── effects/
│       ├── __init__.py
│       ├── base.py                # Base class efek dengan fade-in / fade-out halus
│       ├── rain_effect.py         # Efek hujan dinamis
│       ├── heart_effect.py        # Efek partikel hati & sparkle
│       ├── disco_effect.py        # Efek lampu pesta neon disco
│       ├── fireworks_effect.py    # Efek kembang api multi-ledakan & teks ROCK ON!
│       └── manager.py             # Orkestrator transisi halus antar-efek
└── tests/
    ├── test_gesture_recognizer.py # Unit test klasifikasi gesture & anti-flicker
    ├── test_effects.py            # Unit test rendering & cross-fade efek
    └── test_pipeline.py           # Integration test pipeline frame & UI
```

## Cara Menjalankan Aplikasi

Pastikan berada di direktori `c:\hand-tracking`, lalu jalankan menggunakan virtual environment yang sudah disiapkan:

```powershell
.\venv\Scripts\python.exe main.py
```

Atau aktifkan `venv` terlebih dahulu:

```powershell
.\venv\Scripts\Activate.ps1
python main.py
```

### Opsi Tambahan
```powershell
python main.py --camera 0 --width 1280 --height 720
python main.py --no-mirror
```

## Kontrol Keyboard
- **`ESC`**: Keluar dari aplikasi.
- **`H`**: Tampilkan / sembunyikan HUD panel.
- **`R`**: Coba hubungkan ulang webcam jika kamera sedang offline.

## Menjalankan Test
```powershell
.\venv\Scripts\python.exe -m pytest -v
```
