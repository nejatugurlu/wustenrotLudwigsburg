import numpy as np
import pandas as pd
from stahlHochbau import ozellikleri_getir  # Kütüphaneyi dahil et


class YapiModeli:

  def __init__(self, excel_dosyasi):
    # 1. Ham verileri Excel'den oku
    print(excel_dosyasi)
    self._verileri_oku(excel_dosyasi)

    # 2. Temel sistem boyutlarını belirle
    self.dugum_sayisi = len(self.koordinatlar)
    self.cubuk_sayisi = len(self.elemanlar)
    self.toplam_dof = self.dugum_sayisi * 6  # Her düğümde 6 serbestlik

    # 3. Vektörel ilişkileri kur (Bir kez hesaplanır, hafızada tutulur)
    self.dof_map = self._dof_haritasi_olustur()
    self.L, self.T = self._geometri_ve_donusum_hesapla()

  def _verileri_oku(self, dosya):
    # Excel sayfalarından NumPy dizilerine doğrudan aktarım
    df_dugum = pd.read_excel(dosya, sheet_name="Dugumler")
    # 1. Kullanıcının verdiği serbest düğüm numaralarını sakla (örn: [101, 102, 201...])
    self.dugum_nolari = df_dugum["Dugum"].to_numpy(dtype=int)

    # 2. İNDEKS ÇEVİRİCİ: {Gerçek Düğüm No: Python Matris İndeksi (0, 1, 2...)}
    self.dugum_no_to_idx = {
      no: idx for idx, no in enumerate(self.dugum_nolari)
    }

    df_cubuk = pd.read_excel(dosya, sheet_name="Cubuklar")

    # 1. Kullanıcının verdiği serbest çubuk numaralarını sakla (Örn: [91101, 92101, 94001...])
    self.cubuk_nolari = df_cubuk["Cubuk"].to_numpy(dtype=int)
    #assert len(self.cubuk_no_to_idx) == len(self.cubuk_nolari), "Hata: Excel'de tekrar eden çubuk numarası var!"
    # 2. ÇUBUK İNDEKS ÇEVİRİCİ: {Serbest Çubuk No: Python Matris İndeksi (0, 1, 2...)}
    self.cubuk_no_to_idx = {
      no: idx for idx, no in enumerate(self.cubuk_nolari)
    }
    self.koordinatlar = df_dugum[["X", "Y", "Z"]].to_numpy(dtype=float)

    # Mesnet koşulları (1: Tutulu, 0: Serbest) -> (N_dugum, 6)
    self.mesnetler = df_dugum[
        ["UX", "UY", "UZ", "RX", "RY", "RZ"]
    ].to_numpy(dtype=int)

    df_cubuk = pd.read_excel(dosya, sheet_name="Cubuklar")
    self.cubuk_nolari = df_cubuk["Cubuk"].to_numpy(dtype=int)

    # 3. Başlangıç ve bitiş düğümlerini "- 1" yapmak yerine çevirici sözlükten eşleştir
    bas_idx = [self.dugum_no_to_idx[no] for no in df_cubuk["Baslangic"]]
    bit_idx = [self.dugum_no_to_idx[no] for no in df_cubuk["Bitis"]]
    self.elemanlar = np.column_stack((bas_idx, bit_idx))
    # Çubuk numaraları için de çevirici (CubukYukleri sayfası için gerekli)
    self.cubuk_no_to_idx = {
      no: idx for idx, no in enumerate(self.cubuk_nolari)
    }
    # Kesit değerlerini Excel'den tek tek okumak yerine kütüphaneden vektör olarak çekiyoruz
    self.profil_adlari = df_cubuk["Profil"].tolist()
    self.A, self.Iy, self.Iz, self.J,self.Wy,self.Wz,self.Wt = ozellikleri_getir(self.profil_adlari)

    # 12 kuvvet bileşenine karşılık gelen kesit bölenleri [m2 veya m3]
    # Sıra: [N_i, Vy_i, Vz_i, T_i, My_i, Mz_i,  N_j, Vy_j, Vz_j, T_j, My_j, Mz_j]
    # Not: Kesme kuvvetleri (Vy, Vz) için kesit alanı A, burulma (T) için J (veya burulma mukavemet momenti Wt) kullanılır.
    tek_uc_bolenler = np.column_stack([
      self.A,  # 0: N_i  -> Eksenel gerilme (N / A)
      self.A,  # 1: Vy_i -> Ortalama kayma gerilmesi (Vy / A)
      self.A,  # 2: Vz_i -> Ortalama kayma gerilmesi (Vz / A)
      self.Wt,  # 3: T_i  -> Burulma terimi (T / J veya T / Wt)
      self.Wy,  # 4: My_i -> Eğilme gerilmesi (My / Wy)
      self.Wz,  # 5: Mz_i -> Eğilme gerilmesi (Mz / Wz)
    ])

    # Hem i ucu (ilk 6) hem j ucu (son 6) için yan yana birleştir -> Boyut: (N_cubuk, 12)
    self.kesit_bolenler = np.hstack([tek_uc_bolenler, tek_uc_bolenler])
    np.where(self.kesit_bolenler == 0, 1.0, self.kesit_bolenler)
    # Malzeme özellikleri (Excel'den veya sabit olarak alınabilir)
    self.E = df_cubuk["E"].to_numpy(dtype=float)
    self.G = df_cubuk["G"].to_numpy(dtype=float)
    # Tip sütununu oku (Yoksa varsayılan olarak hepsini 'CERCEVE' kabul et)
    tipler = (
      df_cubuk.get("Tip", pd.Series("CERCEVE", index=df_cubuk.index))
      .astype(str)
      .str.strip()
      .str.upper()
    )
    # (N_cubuk,) boyutunda True/False vektörel maske
    self.capraz_mi = (tipler == "CAPRAZ").to_numpy(dtype=bool)

    # 1. Düşey kolonları tespit et
    bas_k = self.koordinatlar[self.elemanlar[:, 0]]
    bit_k = self.koordinatlar[self.elemanlar[:, 1]]
    kolon_mu = np.isclose(bas_k[:, 0], bit_k[:, 0]) & np.isclose(
      bas_k[:, 1], bit_k[:, 1]
    )

    # 2. Kirişlerin gövdesi düşey duracak şekilde yerel eksen ataletlerini (peklik.py için) hizala
    self.Iy, self.Iz = (
      np.where(kolon_mu, self.Iy, self.Iz),
      np.where(kolon_mu, self.Iz, self.Iy),
    )

    # 3. Gerilme hesabı için kesit bölenlerini (cozum.py için) hizala
    wy_efektif = np.where(kolon_mu, self.Wy, self.Wz)
    wz_efektif = np.where(kolon_mu, self.Wz, self.Wy)
    tek_uc_bolenler = np.column_stack(
      [self.A, self.A, self.A, self.Wt, wy_efektif, wz_efektif]
    )
    self.kesit_bolenler = np.hstack([tek_uc_bolenler, tek_uc_bolenler])

  def _dof_haritasi_olustur(self):
      """Her çubuğun başlangıç ve bitiş düğümlerine ait 12 global DOF indeksini üretir.

        Çıktı boyutu: (N_cubuk, 12)
      """
      i_dugum = self.elemanlar[:, 0]  # Başlangıç düğümleri
      j_dugum = self.elemanlar[:, 1]  # Bitiş düğümleri

      # 0, 1, 2, 3, 4, 5 ofsetlerini vektörel olarak ekle
      ofset = np.arange(6)
      dof_i = i_dugum[:, None] * 6 + ofset  # (N_cubuk, 6)
      dof_j = j_dugum[:, None] * 6 + ofset  # (N_cubuk, 6)

      return np.hstack((dof_i, dof_j))  # (N_cubuk, 12)

  def _geometri_ve_donusum_hesapla(self):
    """Tüm çubukların boylarını (L) ve 12x12 dönüşüm matrislerini (T) döngüsüz hesaplar."""
    bas_koord = self.koordinatlar[self.elemanlar[:, 0]]
    bit_koord = self.koordinatlar[self.elemanlar[:, 1]]

    fark = bit_koord - bas_koord  # (N_cubuk, 3) -> dx, dy, dz
    L = np.linalg.norm(fark, axis=1)  # (N_cubuk,)

    # Doğrultman kosinüsleri (Yerel x ekseni)
    cx = fark / L[:, None]  # (N_cubuk, 3)

    # 3x3 rotasyon matrisi (R) inşası (Düşey kolonlar için özel durum kontrolü dahil)
    R = np.zeros((self.cubuk_sayisi, 3, 3))
    R[:, 0, :] = cx

    # Düşey çubuk kontrolü (cx ve cy sıfıra çok yakınsa)
    dusey_mi = np.isclose(cx[:, 0], 0.0) & np.isclose(cx[:, 1], 0.0)

    # Genel çubuklar için yardımcı vektör (Global Z:)
    yardimci = np.tile([0.0, 0.0, 1.0], (self.cubuk_sayisi, 1))
    # Düşey çubuklar (kolonlar) için yardımcı vektör (Global Y:)
    yardimci[dusey_mi] = [0.0, 1.0, 0.0]
    # Genel çubuklar (X-Z veya eğik düzlem kirişleri) için yardımcı vektör: Global Y ([0, 1, 0])

    # Bu sayede kirişin yerel z ekseni yukarı (+Z) bakar ve düşey yükler doğrudan My üretir!
    yardimci = np.tile([0.0, 1.0, 0.0], (self.cubuk_sayisi, 1))

    # Sadece tam Y ekseni boyunca uzanan kirişler için yardımcı vektör: Global Z ([0, 0, 1])
    y_yonu_mu = np.isclose(cx[:, 0], 0.0) & np.isclose(cx[:, 2], 0.0)
    yardimci[y_yonu_mu] = [0.0, 0.0, 1.0]

    # Yerel z ekseni = yerel x (çarpım) yardımcı vektör
    cz = np.cross(cx, yardimci)
    cz /= np.linalg.norm(cz, axis=1)[:, None]

    # Yerel y ekseni = yerel z (çarpım) yerel x
    cy = np.cross(cz, cx)

    R[:, 1, :] = cy
    R[:, 2, :] = cz

    # 3x3 R matrisini blok köşegen olarak 12x12 T matrisine genişlet
    T = np.zeros((self.cubuk_sayisi, 12, 12))
    for k in range(4):
      T[:, k * 3 : (k + 1) * 3, k * 3 : (k + 1) * 3] = R

    return L, T
