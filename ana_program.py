import cozum
import enerji  # Yeni enerji modülümüz
from model import YapiModeli
import peklik
import yukler
import numpy as np

#dosya="wustenrot_3d_model

def main():
  girdi_dosyasi = "wustenrot_3d_model.xlsx"
  cikti_dosyasi = "wustenrot_3d_model_sonuc.xlsx"
  print(girdi_dosyasi)

  # 1. Yapı modelini kur (Geometri, profiller, dof_map ve T matrisi oluşur)
  sistem = YapiModeli(girdi_dosyasi)

  # 2. Global rijitlik matrisini oluştur
  K_global, k_local = peklik.global_peklik_olustur(sistem)

  # 3. Global yük vektörünü oluştur
  F_global, f_fef_local = yukler.global_yuk_olustur(sistem, girdi_dosyasi)

  # 4. Sistemi çöz ve iç kuvvetleri bul
  U_dugum, R_mesnet, f_cubuk_local = cozum.sistemi_coz(
      sistem, K_global, F_global, k_local, f_fef_local
  )
  # Teşhis Kodu (Sorunu nokta atışı yakalamak için)
  print("--- DÜĞÜM VE MESNET KONTROLÜ ---")
  for i in range(sistem.dugum_sayisi):
    print(
      f"Satır {i} | Düğüm No: {sistem.dugum_nolari[i]} | Mesnet:"
      f" {sistem.mesnetler[i]} | Deplasman: {np.round(U_dugum[i], 5)}"
    )

  print("\n--- ÇUBUK BAĞLANTI KONTROLÜ ---")
  for c in range(sistem.cubuk_sayisi):
    b_idx, s_idx = sistem.elemanlar[c]
    print(
      f"Çubuk {sistem.cubuk_nolari[c]}: Düğüm {sistem.dugum_nolari[b_idx]} ->"
      f" Düğüm {sistem.dugum_nolari[s_idx]}"
    )
  # 5. Sonuçları Excel'e aktar
  cozum.sonuclari_excele_yaz(
      sistem, U_dugum, R_mesnet, f_cubuk_local, cikti_dosyasi
  )
  print(f"Analiz başarıyla tamamlandı. Sonuçlar '{cikti_dosyasi}' dosyasına yazıldı.")
  # 2. Enerji Minimizasyonu Çözümü (EFEM)
  f_cubuk_efem, min_pi = enerji.enerji_ile_coz(
      sistem, K_global, F_global, k_local, f_fef_local
  )
  print(f"Sistem Minimum Potansiyel Enerjisi (Pi): {min_pi:.4f} kNm")

  # 3. Yalnızca Kuvvetleri Alt Alta Excel'e Yaz
  cozum.karsilastirmali_kuvvet_yaz(
      sistem, f_cubuk_local, f_cubuk_efem, "fem_efem_kuvvetler.xlsx"
  )


if __name__ == "__main__":
  main()


