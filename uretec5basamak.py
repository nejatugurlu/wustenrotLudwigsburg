import numpy as np
import pandas as pd

def cerceve_cogalt_ve_bagla(
    sablon_dugumler,  # ['Dugum', 'X', 'Z', 'UX', 'UY', 'UZ', 'RX', 'RY', 'RZ', 'Baglanti']
    sablon_cubuklar,  # ['Cubuk', 'Baslangic', 'Bitis', 'Profil', 'Tip', 'Grup'] (Grup: 'KOLON', 'KIRIS', 'CAPRAZ')
    sablon_dugum_yuk,  # ['Durum', 'Dugum', 'FX', 'FY', 'FZ', 'MX', 'MY', 'MZ']
    sablon_cubuk_yuk,  # ['Durum', 'Cubuk', 'qx', 'qy', 'qz', 'Px', 'Py', 'Pz', 'a']

    y_akslari,  # Örn: [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0] (7 çerçeve)
    bag_kiris_profil="IPE240",
    capraz_akslari="DIS",

    dosya_adi="wustenrot_3d_model.xlsx",

):
  """Şablon çerçeveyi 5 basamaklı numaralandırma kuralıyla çoğaltır:

  - Düğümler: 10001..10135 (1. çerçeve), 20001..20135 (2. çerçeve)...
  - Kolonlar: 91101.. (1. çerçeve), 91201.. (2. çerçeve)...
  - Ana Kirişler: 92101.. (1. çerçeve), 92201.. (2. çerçeve)...
  - Çaprazlar: 93101..
  - Boyuna Bağ Kirişleri: 94001.. (Sadece Baglanti == 1 olan düğümlere atılır)
  """
  tum_dugumler = []
  tum_cubuklar = []
  tum_dugum_yuk = []
  tum_cubuk_yuk = []

  E_celik, G_celik = 2.1e8, 8.1e7
  toplam_aks = len(y_akslari)
  if capraz_akslari == "DIS":
    aktif_capraz_akslari = set((0, toplam_aks - 1))
  elif capraz_akslari == "HEPSI":
    aktif_capraz_akslari = set(range(toplam_aks))
  elif capraz_akslari is None:
    aktif_capraz_akslari = set()
  else:
    aktif_capraz_akslari = set(
        idx if idx >= 0 else toplam_aks + idx for idx in capraz_akslari
    )

  aks_dugum_haritasi = {}

  # 1. HER Y AKSI (ÇERÇEVE) İÇİN ÇOĞALTMA
  for aks_idx, y_koord in enumerate(y_akslari):
    cerceve_no = aks_idx + 1  # 1, 2, ..., 7
    aks_dugum_haritasi[aks_idx] = {}

    # A. Düğümler (10001, 20001...)
    # Şablondaki düğüm numarasının son 3 hanesini (sıra no) al
    for _, row in sablon_dugumler.iterrows():
      ham_d = int(row["Dugum"])
      sira_no = ham_d % 1000  # 10001 -> 1, 10135 -> 135
      yeni_d_no = cerceve_no * 10000 + sira_no
      aks_dugum_haritasi[aks_idx][ham_d] = yeni_d_no

      tum_dugumler.append([
          yeni_d_no,
          row["X"],
          y_koord,
          row["Z"],
          int(row["UX"]),
          int(row["UY"]),
          int(row["UZ"]),
          int(row["RX"]),
          int(row["RY"]),
          int(row["RZ"]),
      ])

  # B. Çubuklar (Şablondaki bağımsız numaraları koruyarak çoğalt)
  cubuk_eslesme = {}  # {sablon_cubuk_no: yeni_cubuk_no}
  cubuk_adim = 100  # Çerçevede 100'den fazla eleman varsa 1000 yapabilirsiniz

  for _, row in sablon_cubuklar.iterrows():
      tip = str(row["Tip"]).strip().upper()
      if tip == "CAPRAZ" and (aks_idx not in aktif_capraz_akslari):
          continue

      ham_c = int(row["Cubuk"])
      # Şablondaki bağımsız numaranın üzerine çerçeve adımı ekle
      # Örn: 91101 -> 1. aks: 91101, 2. aks: 91201, 3. aks: 91301
      yeni_c_no = ham_c + (aks_idx * cubuk_adim)
      cubuk_eslesme[ham_c] = yeni_c_no
      print("Mevcut aks haritası:", aks_dugum_haritasi[aks_idx])
      print("Aranan başlangıç:", row["Baslangic"], "Aranan bitiş:", row["Bitis"])
      yeni_bas = aks_dugum_haritasi[aks_idx][int(row["Baslangic"])]
      yeni_bit = aks_dugum_haritasi[aks_idx][int(row["Bitis"])]

      ex_i = float(row["ex_i"]) if "ex_i" in sablon_cubuklar.columns else 0.0
      ey_i = float(row["ey_i"]) if "ey_i" in sablon_cubuklar.columns else 0.0
      ez_i = float(row["ez_i"]) if "ez_i" in sablon_cubuklar.columns else 0.0
      ex_j = float(row["ex_j"]) if "ex_j" in sablon_cubuklar.columns else 0.0
      ey_j = float(row["ey_j"]) if "ey_j" in sablon_cubuklar.columns else 0.0
      ez_j = float(row["ez_j"]) if "ez_j" in sablon_cubuklar.columns else 0.0

      tum_cubuklar.append([
          yeni_c_no,
          yeni_bas,
          yeni_bit,
          row["Profil"],
          tip,
          E_celik,
          G_celik,
          ex_i,
          ey_i,
          ez_i,
          ex_j,
          ey_j,
          ez_j,
      ])
    # C. Düğüm Yükleri (Durum sütunu dahil)
  if not sablon_dugum_yuk.empty:
    for _, row in sablon_dugum_yuk.iterrows():
        yeni_d_no = aks_dugum_haritasi[aks_idx][int(row["Dugum"])]
        durum = row["Durum"] if "Durum" in sablon_dugum_yuk.columns else "G"
        tum_dugum_yuk.append([
            durum,
            yeni_d_no,
            row["FX"],
            row["FY"],
            row["FZ"],
            row["MX"],
            row["MY"],
            row["MZ"],
    ])

# D. Çubuk Yükleri (Durum sütunu dahil)
    if not sablon_cubuk_yuk.empty:
      for _, row in sablon_cubuk_yuk.iterrows():
        ham_c = int(row["Cubuk"])
        if ham_c in cubuk_eslesme:
          durum = row["Durum"] if "Durum" in sablon_cubuk_yuk.columns else "G"
          tum_cubuk_yuk.append([
              durum,
              cubuk_eslesme[ham_c],
              row["qx"],
              row["qy"],
              row["qz"],
              row["Px"],
              row["Py"],
              row["Pz"],
              row["a"],
          ])

  # 2. BOYUNA BAĞ KİRİŞLERİ (94001... -> Sadece Baglanti == 1 olan düğümler)
  if "Baglanti" in sablon_dugumler.columns:
    baglanacak_dugumler = sablon_dugumler[sablon_dugumler["Baglanti"] == 1][
        "Dugum"
    ].astype(int)
  else:
    baglanacak_dugumler = sablon_dugumler[sablon_dugumler["Z"] > 0][
        "Dugum"
    ].astype(int)

  bag_sayac = 94001
  for aks_idx in range(toplam_aks - 1):
    for sablon_d in baglanacak_dugumler:
      bas_d = aks_dugum_haritasi[aks_idx][sablon_d]
      bit_d = aks_dugum_haritasi[aks_idx + 1][sablon_d]
      tum_cubuklar.append([
          bag_sayac,
          bas_d,
          bit_d,
          bag_kiris_profil,
          "CERCEVE",
          E_celik,
          G_celik,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
          0.0,
      ])
      bag_sayac += 1

  # 3. EXCEL DOSYASINA YAZ
  df_d = pd.DataFrame(
      tum_dugumler,
      columns=["Dugum", "X", "Y", "Z", "UX", "UY", "UZ", "RX", "RY", "RZ"],
  )
  df_c = pd.DataFrame(
      tum_cubuklar,
      columns=[
          "Cubuk",
          "Baslangic",
          "Bitis",
          "Profil",
          "Tip",
          "E",
          "G",
          "ex_i",
          "ey_i",
          "ez_i",
          "ex_j",
          "ey_j",
          "ez_j",
      ],
  )
  df_dy = pd.DataFrame(
      tum_dugum_yuk,
      columns=["Durum", "Dugum", "FX", "FY", "FZ", "MX", "MY", "MZ"],
  )
  df_cy = pd.DataFrame(
      tum_cubuk_yuk,
      columns=["Durum", "Cubuk", "qx", "qy", "qz", "Px", "Py", "Pz", "a"],
  )

  with pd.ExcelWriter(dosya_adi, engine="openpyxl") as writer:
    df_d.to_excel(writer, sheet_name="Dugumler", index=False)
    df_c.to_excel(writer, sheet_name="Cubuklar", index=False)
    df_dy.to_excel(writer, sheet_name="DugumYukleri", index=False)
    df_cy.to_excel(writer, sheet_name="CubukYukleri", index=False)

  print(
      f"'{dosya_adi}' oluşturuldu: {len(df_d)} düğüm, {len(df_c)} çubuk"
      f" ({toplam_aks} çerçeve)."
  )

def exceldan_sablon_oku_ve_uret(
      sablon_dosyasi="sablon_cerceve.xlsx",
      cikti_dosyasi="wustenrot_3d_model.xlsx",
      y_akslari=None,
      bag_kiris_profil="IPE240",
      capraz_akslari="DIS",
):
  """Kullanıcının hazırladığı tek çerçeve şablon Excel'ini okur, çoğaltır

  ve ana analiz programına hazır yeni Excel dosyasını üretir.
  """
  if y_akslari is None:
      y_akslari = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0]

  # 1. Şablon Excel sayfalarını oku
  df_dugum = pd.read_excel(sablon_dosyasi, sheet_name="Dugumler")
  df_cubuk = pd.read_excel(sablon_dosyasi, sheet_name="Cubuklar")
  print(df_dugum)
  print(df_cubuk)
  # Yük sayfaları yoksa veya boşsa boş DataFrame oluştur (hata vermemesi için)
  try:
      df_dugum_yuk = pd.read_excel(sablon_dosyasi, sheet_name="DugumYukleri")
  except ValueError:
      df_dugum_yuk = pd.DataFrame(
          columns=["Durum", "Dugum", "FX", "FY", "FZ", "MX", "MY", "MZ"]
      )

  try:
      df_cubuk_yuk = pd.read_excel(sablon_dosyasi, sheet_name="CubukYukleri")
  except ValueError:
      df_cubuk_yuk = pd.DataFrame(
          columns=["Durum", "Cubuk", "qx", "qy", "qz", "Px", "Py", "Pz", "a"]
      )
  # 2. Çoğaltma ve bağlama motorunu çalıştır
  cerceve_cogalt_ve_bagla(
      sablon_dugumler=df_dugum,
      sablon_cubuklar=df_cubuk,
      sablon_dugum_yuk=df_dugum_yuk,
      sablon_cubuk_yuk=df_cubuk_yuk,

      y_akslari=y_akslari,
      bag_kiris_profil=bag_kiris_profil,
      capraz_akslari=capraz_akslari,
      dosya_adi=cikti_dosyasi,

  )

# Doğrudan uretec.py çalıştırıldığında devreye girecek blok:
if __name__ == "__main__":
  exceldan_sablon_oku_ve_uret(
      sablon_dosyasi="sablon_cerceve.xlsx",
      cikti_dosyasi="wustenrot_3d_model.xlsx",

      y_akslari=list((0.0, 6.0, 12.0, 18.0, 24.0, 30.0, 36.0)),
      bag_kiris_profil="IPE240",
      capraz_akslari="DIS",
  )
