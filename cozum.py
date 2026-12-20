import numpy as np
import pandas as pd


def sistemi_coz(model, K_global, F_global, k_local, f_fef_local):
  """Mesnet koşullarını uygular, deplasmanları, reaksiyonları ve çubuk uç kuvvetlerini hesaplar."""
  # 1. Serbest ve Tutulu DOF indekslerini belirle (mesnetler: 1=Tutulu, 0=Serbest)
  tutulu_maske = model.mesnetler.flatten() == 1
  serbest_dof = np.where(~tutulu_maske)[0]
  tutulu_dof = np.where(tutulu_maske)[0]

  # 2. İndirgenmiş (Serbest) Rijitlik Matrisi ve Yük Vektörü
  K_ff = K_global[np.ix_(serbest_dof, serbest_dof)]
  F_f = F_global[serbest_dof]

  # 3. Denklem Takımını Çöz (U_f = K_ff^-1 * F_f)
  U_global = np.zeros(model.toplam_dof, dtype=float)
  U_global[serbest_dof] = np.linalg.solve(K_ff, F_f)

  # 4. Mesnet Reaksiyonlarını Hesapla (R = K_rf * U_f - F_r)
  # Not: Çubuk yüklerinden gelen ankastrelik etkileri F_global içinde (-f_fef) olarak bulunduğu için
  # K @ U - F işlemi doğrudan gerçek mesnet tepkilerini verir.
  reaksiyonlar_vektor = K_global @ U_global - F_global
  R_mesnet = reaksiyonlar_vektor.reshape((model.dugum_sayisi, 6))

  # 5. Çubuk Yerel Uç Kuvvetlerini Hesapla (Vektörel)
  # Her çubuğun kendi 12 global deplasmanını çek: (N_cubuk, 12)
  u_cubuk_global = U_global[model.dof_map]

  # Global deplasmanları yerel eksene çevir: u_local = T @ u_global
  u_cubuk_local = np.einsum("nij,nj->ni", model.T, u_cubuk_global)

  # Yerel uç kuvvetleri: f_local = k_local @ u_local + f_fef_local
  f_cubuk_local = np.einsum("nij,nj->ni", k_local, u_cubuk_local) + f_fef_local


  # Çapraz elemanlarda yapay mikro rijitlikten (1e-6) doğan sayısal artıkları sıfırla
  if np.any(model.capraz_mi):
    moment_kesme_indeksleri = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    f_cubuk_local[np.ix_(model.capraz_mi, moment_kesme_indeksleri)] = 0.0

  return U_global.reshape((model.dugum_sayisi, 6)), R_mesnet, f_cubuk_local


def sonuclari_excele_yaz(model, U_dugum, R_mesnet, f_cubuk_local, cikti_dosyasi):
  """Hesaplanan sonuçları düzenli ve 2 ondalık basamağa yuvarlanmış tablolar halinde Excel'e yazar."""
  dugum_nolar = np.arange(1, model.dugum_sayisi + 1)
  cubuk_nolar = np.arange(1, model.cubuk_sayisi + 1)

  # 1. Düğüm Deplasmanları Tablosu
  df_disp = pd.DataFrame(
      np.round(U_dugum, 5), columns=["UX", "UY", "UZ", "RX", "RY", "RZ"]
  )
  df_disp.insert(0, "Dugum", model.dugum_nolari)

  # 2. Mesnet Reaksiyonları Tablosu (Sadece mesnetli düğümleri filtrele)
  mesnetli_dugumler = np.any(model.mesnetler == 1, axis=1)
  df_reak = pd.DataFrame(
      np.round(R_mesnet[mesnetli_dugumler], 2),
      columns=["RX_Kuvvet", "RY_Kuvvet", "RZ_Kuvvet", "MX", "MY", "MZ"],
  )
  df_reak.insert(0, "Dugum", model.dugum_nolari[mesnetli_dugumler])

  # 3. Çubuk Uç Kuvvetleri Tablosu (Profil adı dahil, 2 basamak yuvarlanmış)
  kolonlar = [
      "N_i",
      "Vy_i",
      "Vz_i",
      "T_i",
      "My_i",
      "Mz_i",
      "N_j",
      "Vy_j",
      "Vz_j",
      "T_j",
      "My_j",
      "Mz_j",
  ]
  bas_dugumler = model.dugum_nolari[model.elemanlar[:, 0]]
  bit_dugumler = model.dugum_nolari[model.elemanlar[:, 1]]

  df_kuvvet = pd.DataFrame(np.round(f_cubuk_local, 2), columns=kolonlar)
  df_kuvvet.insert(0, "Cubuk", model.cubuk_nolari)
  df_kuvvet.insert(1, "Bas_Dugum", bas_dugumler)
  df_kuvvet.insert(2, "Bit_Dugum", bit_dugumler)
  df_kuvvet.insert(3, "Profil", model.profil_adlari)
  df_kuvvet.insert(4, "Tip", np.where(model.capraz_mi, "CAPRAZ", "CERCEVE"))

  sigma_cubuk_local = (f_cubuk_local / model.kesit_bolenler) / 1000.0

  sigkolon_isimleri = [
      "SigmN_i", "SigmVy_i", "SigmVz_i", "SigmT_i", "SigmMy_i", "SigmMz_i",
      "SigmN_j", "SigmVy_j", "SigmVz_j", "SigmT_j", "SigmMy_j", "SigmMz_j"
  ]

  df_sonuc_sigma = pd.DataFrame(sigma_cubuk_local, columns=sigkolon_isimleri).round(6)
  df_sonuc_sigma.insert(0, "Cubuk", model.cubuk_nolari)
  df_sonuc_sigma.insert(1, "Bas_Dugum", bas_dugumler)
  df_sonuc_sigma.insert(2, "Bit_Dugum", bit_dugumler)

  # Emniyet gerilmesi sınırı (Örn: S235 çeliği için emniyet gerilmesi = 140 MPa)
  EMNIYET_SINIRI_MPA = 14.0

  def gerilme_renklendir(val):
      """
      Sadece sayısal değerleri kontrol eder; mutlak değeri sınırı aşıyorsa
      yazıyı kırmızı ve kalın yapar.
      """
      if isinstance(val, (int, float)) and abs(val) > EMNIYET_SINIRI_MPA:
          return "color: red; font-weight: bold;"
      return ""

  # Renklendirme uygulanacak sütunları seç (Cubuk_ID hariç tüm gerilme sütunları)
  gerilme_sutunlari = [col for col in df_sonuc_sigma.columns if col != "Cubuk_ID"]

  # Styler nesnesini oluştur
  styler_sigma = df_sonuc_sigma.style.map(gerilme_renklendir, subset=gerilme_sutunlari)

  with pd.ExcelWriter(cikti_dosyasi, engine="openpyxl") as writer:
    df_disp.to_excel(writer, sheet_name="Deplasmanlar", index=False)
    df_reak.to_excel(writer, sheet_name="Reaksiyonlar", index=False)
    df_kuvvet.to_excel(writer, sheet_name="CubukKuvvetleri", index=False)
    styler_sigma.to_excel(writer, sheet_name="CubukGerilmeleri", index=False)

def karsilastirmali_kuvvet_yaz(
    model, f_fem, f_efem, cikti_dosyasi="fem_efem_karsilastirma.xlsx"
):
  """Her çubuk için FEM ve EFEM (Enerji Metodu) uç kuvvetlerini alt alta tek tabloda Excel'e yazar."""
  kolonlar = [
      "N_i",
      "Vy_i",
      "Vz_i",
      "T_i",
      "My_i",
      "Mz_i",
      "N_j",
      "Vy_j",
      "Vz_j",
      "T_j",
      "My_j",
      "Mz_j",
  ]
  bas_dugumler = model.dugum_nolari[model.elemanlar[:, 0]]
  bit_dugumler = model.dugum_nolari[model.elemanlar[:, 1]]
  tipler = np.where(model.capraz_mi, "CAPRAZ", "CERCEVE")

  satirlar = []
  for i in range(model.cubuk_sayisi):
    ortak_bilgi = [
        model.cubuk_nolari[i],
        bas_dugumler[i],
        bit_dugumler[i],
        model.profil_adlari[i],
        tipler[i],
    ]
    # 1. Satır: Klasik FEM
    satirlar.append(ortak_bilgi + ["FEM"] + list(np.round(f_fem[i], 2)))
    # 2. Satır: Enerji Metodu (EFEM)
    satirlar.append(ortak_bilgi + ["EFEM"] + list(np.round(f_efem[i], 2)))

  tum_kolonlar = [
      "Cubuk",
      "Bas_Dugum",
      "Bit_Dugum",
      "Profil",
      "Tip",
      "Yontem",
  ] + kolonlar
  df_karsilastirma = pd.DataFrame(satirlar, columns=tum_kolonlar)

  with pd.ExcelWriter(cikti_dosyasi, engine="openpyxl") as writer:
    df_karsilastirma.to_excel(writer, sheet_name="FEM_vs_EFEM", index=False)

  print(f"FEM ve EFEM alt alta karşılaştırma tablosu '{cikti_dosyasi}' dosyasına yazıldı.")


