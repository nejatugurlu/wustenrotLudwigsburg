import numpy as np
import pandas as pd


def _ankastrelik_kuvvetleri_hesapla(model, excel_dosyasi):
  """Çubuk üzeri yayılı ve tekil yüklerden (N_cubuk, 12) boyutunda yerel ankastrelik uç kuvvetleri (f_fef) üretir."""
  f_fef_local = np.zeros((model.cubuk_sayisi, 12), dtype=float)

  try:
    df_yuk = pd.read_excel(excel_dosyasi, sheet_name="CubukYukleri")
  except ValueError:
    # Excel'de CubukYukleri sayfası yoksa sıfır matrisi döndür
    return f_fef_local

  if df_yuk.empty:
    return f_fef_local

  # Çubuk indeksleri (Excel'de 1'den başlıyorsa -1)
  # İNDEKS ÇEVİRİCİ: Excel'deki serbest çubuk numarasını Python indeksine çevir
  c_idx = np.array(
      [model.cubuk_no_to_idx[no] for no in df_yuk["Cubuk"]], dtype=int
  )
  L = model.L[c_idx]

  # 1. Düzgün Yayılı Yükler (Yerel eksenlerde qx, qy, qz)
  qx = df_yuk.get("qx", pd.Series(0.0, index=df_yuk.index)).to_numpy(
      dtype=float
  )
  qy = df_yuk.get("qy", pd.Series(0.0, index=df_yuk.index)).to_numpy(
      dtype=float
  )
  qz = df_yuk.get("qz", pd.Series(0.0, index=df_yuk.index)).to_numpy(
      dtype=float
  )

  # Yerel x (Eksenel)
  fx1_q = -qx * L / 2.0
  fx2_q = -qx * L / 2.0

  # Yerel y (z ekseni etrafında eğilme: v ve rz)
  fy1_q = -qy * L / 2.0
  mz1_q = -qy * (L**2) / 12.0
  fy2_q = -qy * L / 2.0
  mz2_q = qy * (L**2) / 12.0

  # Yerel z (y ekseni etrafında eğilme: w ve ry - Sağ el kuralına göre işaretlere dikkat)
  fz1_q = -qz * L / 2.0
  my1_q = qz * (L**2) / 12.0
  fz2_q = -qz * L / 2.0
  my2_q = -qz * (L**2) / 12.0

  # 2. Tekil Yükler (Başlangıç düğümünden 'a' mesafesinde Px, Py, Pz)
  Px = df_yuk.get("Px", pd.Series(0.0, index=df_yuk.index)).to_numpy(
      dtype=float
  )
  Py = df_yuk.get("Py", pd.Series(0.0, index=df_yuk.index)).to_numpy(
      dtype=float
  )
  Pz = df_yuk.get("Pz", pd.Series(0.0, index=df_yuk.index)).to_numpy(
      dtype=float
  )
  a = df_yuk.get("a", pd.Series(0.0, index=df_yuk.index)).to_numpy(dtype=float)
  b = L - a

  # Yerel x (Eksenel tekil)
  fx1_p = -Px * b / L
  fx2_p = -Px * a / L

  # Yerel y (z etrafında eğilme)
  fy1_p = -Py * (b**2) * (3 * a + b) / (L**3)
  mz1_p = -Py * a * (b**2) / (L**2)
  fy2_p = -Py * (a**2) * (a + 3 * b) / (L**3)
  mz2_p = Py * (a**2) * b / (L**2)

  # Yerel z (y etrafında eğilme)
  fz1_p = -Pz * (b**2) * (3 * a + b) / (L**3)
  my1_p = Pz * a * (b**2) / (L**2)
  fz2_p = -Pz * (a**2) * (a + 3 * b) / (L**3)
  my2_p = -Pz * (a**2) * b / (L**2)

  # Aynı çubukta birden fazla yük satırı varsa vektörel olarak üst üste topla
  np.add.at(f_fef_local, (c_idx, 0), fx1_q + fx1_p)
  np.add.at(f_fef_local, (c_idx, 1), fy1_q + fy1_p)
  np.add.at(f_fef_local, (c_idx, 2), fz1_q + fz1_p)
  np.add.at(f_fef_local, (c_idx, 4), my1_q + my1_p)
  np.add.at(f_fef_local, (c_idx, 5), mz1_q + mz1_p)

  np.add.at(f_fef_local, (c_idx, 6), fx2_q + fx2_p)
  np.add.at(f_fef_local, (c_idx, 7), fy2_q + fy2_p)
  np.add.at(f_fef_local, (c_idx, 8), fz2_q + fz2_p)
  np.add.at(f_fef_local, (c_idx, 10), my2_q + my2_p)
  np.add.at(f_fef_local, (c_idx, 11), mz2_q + mz2_p)

  # yukler.py içinde _ankastrelik_kuvvetleri_hesapla fonksiyonunun sonuna eklenecek kısım:
  if np.any(model.capraz_mi):
      # Eksenel ankastrelik kuvvetlerini (0 ve 6) koru, kesme ve momentleri (1..5, 7..11) sıfırla
      moment_kesme_indeksleri = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
      f_fef_local[np.ix_(model.capraz_mi, moment_kesme_indeksleri)] = 0.0
  return f_fef_local


def global_yuk_olustur(model, excel_dosyasi):
  """Düğüm yüklerini ve eşdeğer çubuk yüklerini birleştirerek global F vektörünü oluşturur."""
  F_global = np.zeros(model.toplam_dof, dtype=float)

  # A. Düğüm Noktası Yüklerini Oku ve Ekle
  try:
    df_dugum_yuk = pd.read_excel(excel_dosyasi, sheet_name="DugumYukleri")
    if not df_dugum_yuk.empty:
      # İNDEKS ÇEVİRİCİ: Excel'deki serbest düğüm numarasını Python indeksine çevir
      d_idx = np.array(
          [model.dugum_no_to_idx[no] for no in df_dugum_yuk["Dugum"]],
          dtype=int,
      )
      kuvvetler = df_dugum_yuk[
          ["FX", "FY", "FZ", "MX", "MY", "MZ"]
      ].to_numpy(dtype=float)

      # Her düğümün 6 serbestlik indeksini hesapla ve ekle
      dof_indeksleri = d_idx[:, None] * 6 + np.arange(6)
      np.add.at(F_global, dof_indeksleri, kuvvetler)
  except ValueError:
    pass

  # B. Çubuk Üzeri Yükleri Hesapla (Ankastrelik Uç Kuvvetleri)
  f_fef_local = _ankastrelik_kuvvetleri_hesapla(model, excel_dosyasi)

  # Düğüm noktalarına etkiyen eşdeğer yükler ankastrelik kuvvetlerinin TERS işaretlisidir (-f_fef)
  # Global eksene dönüşüm: F_esdeger_global = T^T @ (-f_fef_local)
  F_cubuk_global = np.einsum("nji,nj->ni", model.T, -f_fef_local)

  # dof_map kullanarak global F vektörüne döngüsüz ekle (Assembly)
  np.add.at(F_global, model.dof_map, F_cubuk_global)

  # İç kuvvet hesabında kullanılmak üzere f_fef_local'i de döndürüyoruz
  return F_global, f_fef_local


