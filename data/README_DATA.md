# Veri Setleri ve USGS Spektral Kütüphanesi

## 1. Paket İçindeki Referans Kütüphane (`usgs_library/cuprite_reference_spectra.json`)
Projenin çevrimdışı (offline) ve tek komutla çalışabilmesi için `cuprite_reference_spectra.json` dosyası dahildir.
- **Şeffaflık Notu:** Bu JSON dosyası ham USGS SPLIB07 ölçümlerinin kopyası değil; Clark et al. (2003) *Tetracorder* ve Kokaly et al. (2017) *USGS SPLIB07* yayınlarındaki tanısal soğurma bant merkezlerine kalibre edilmiş analitik referans spektrumlarını içerir.
- Gerçek USGS SPLIB07 ASCII dosyaları doğrudan `hsi_detection.io.load_usgs_splib07_ascii()` ile yüklenebilir.

## 2. Gerçek AVIRIS Cuprite Verisi
- **NASA JPL AVIRIS Data Portal:** https://aviris.jpl.nasa.gov/dataportal/
- `CupriteS1_R188.mat` veya ENVI (`.hdr` + binary) dosyasını `data/raw/cuprite/` altına koyup çalıştırın:
  ```bash
  python scripts/run_pipeline.py --mode aviris --input data/raw/cuprite/CupriteS1_R188.mat
  ```

## 3. Gerçek EnMAP L2A Verisi
- **DLR EnMAP EOWEB:** https://eoweb.dlr.de/
- `*-SPECTRAL_IMAGE.TIF` ve `*-METADATA.XML` dosyalarını `data/raw/enmap/` altına yerleştirip (`pip install rasterio` sonrası) çalıştırın:
  ```bash
  python scripts/run_pipeline.py --mode enmap --input data/raw/enmap/<PRODUCT>-SPECTRAL_IMAGE.TIF --skip-local-rx
  ```

## 4. CRISM (Mars Reconnaissance Orbiter) Uyumluluğu
- ENVI formatındaki CRISM MTRDR/TRDR küpleri doğrudan `load_envi()` ile yüklenebilir.
- `preprocessing/continuum.py` içindeki üst dışbükey zarf süreklilik giderme ve bant derinliği fonksiyonları CRISM özet parametreleriyle (`BD2210`, `BD1900`, `BD2265`, `BDCARB`) doğrudan örtüşür.
