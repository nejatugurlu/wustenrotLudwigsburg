import numpy as np


def yerel_peklik_matrisleri(model):
  """Tüm çubuklar için (N_cubuk, 12, 12) boyutunda yerel rijitlik matrislerini üretir."""
  N = model.cubuk_sayisi
  k_local = np.zeros((N, 12, 12), dtype=float)

  # Okunabilirliği artırmak için modelden vektörleri kısa isimlere alalım
  E, G = model.E, model.G
  A, Iy, Iz, J = model.A, model.Iy, model.Iz, model.J
  L = model.L
  L2 = L**2
  L3 = L**3
  print(A,Iy,Iz,J)
  # 1. Eksenel Rijitlik (Yerel x ekseni: indeks 0 ve 6)
  ea_l = (E * A) / L
  k_local[:, 0, 0] = ea_l
  k_local[:, 0, 6] = -ea_l
  k_local[:, 6, 0] = -ea_l
  k_local[:, 6, 6] = ea_l

  # 2. Burulma Rijitliği (Yerel x etrafında dönme: indeks 3 ve 9)
  gj_l = (G * J) / L
  k_local[:, 3, 3] = gj_l
  k_local[:, 3, 9] = -gj_l
  k_local[:, 9, 3] = -gj_l
  k_local[:, 9, 9] = gj_l

  # 3. Eğilme - Yerel z ekseni etrafında (y-düzleminde eğilme: v1, rz1, v2, rz2 -> indeks 1, 5, 7, 11)
  eiz_l3 = 12 * E * Iz / L3
  eiz_l2 = 6 * E * Iz / L2
  eiz_l = 4 * E * Iz / L
  eiz_l_half = 2 * E * Iz / L

  k_local[:, 1, 1] = eiz_l3
  k_local[:, 1, 5] = eiz_l2
  k_local[:, 1, 7] = -eiz_l3
  k_local[:, 1, 11] = eiz_l2

  k_local[:, 5, 1] = eiz_l2
  k_local[:, 5, 5] = eiz_l
  k_local[:, 5, 7] = -eiz_l2
  k_local[:, 5, 11] = eiz_l_half

  k_local[:, 7, 1] = -eiz_l3
  k_local[:, 7, 5] = -eiz_l2
  k_local[:, 7, 7] = eiz_l3
  k_local[:, 7, 11] = -eiz_l2

  k_local[:, 11, 1] = eiz_l2
  k_local[:, 11, 5] = eiz_l_half
  k_local[:, 11, 7] = -eiz_l2
  k_local[:, 11, 11] = eiz_l

  # 4. Eğilme - Yerel y ekseni etrafında (z-düzleminde eğilme: w1, ry1, w2, ry2 -> indeks 2, 4, 8, 10)
  # Sağ el kuralı işaret konvansiyonuna dikkat:
  eiy_l3 = 12 * E * Iy / L3
  eiy_l2 = 6 * E * Iy / L2
  eiy_l = 4 * E * Iy / L
  eiy_l_half = 2 * E * Iy / L

  k_local[:, 2, 2] = eiy_l3
  k_local[:, 2, 4] = -eiy_l2
  k_local[:, 2, 8] = -eiy_l3
  k_local[:, 2, 10] = -eiy_l2

  k_local[:, 4, 2] = -eiy_l2
  k_local[:, 4, 4] = eiy_l
  k_local[:, 4, 8] = eiy_l2
  k_local[:, 4, 10] = eiy_l_half

  k_local[:, 8, 2] = -eiy_l3
  k_local[:, 8, 4] = eiy_l2
  k_local[:, 8, 8] = eiy_l3
  k_local[:, 8, 10] = eiy_l2

  k_local[:, 10, 2] = -eiy_l2
  k_local[:, 10, 4] = eiy_l_half
  k_local[:, 10, 8] = eiy_l2
  k_local[:, 10, 10] = eiy_l

  # Çapraz (iki ucu mafsallı) elemanlar için maskeleme
  if np.any(model.capraz_mi):
    # Eksenel rijitliği (0 ve 6 indeksleri) yedekle
    ea_l_yedek = k_local[model.capraz_mi, 0, 0].copy()

    # Çapraz çubukların tüm 12x12 matrisini sıfırla
    k_local[model.capraz_mi, :, :] = 0.0

    # Sadece eksenel rijitliği geri yükle
    k_local[model.capraz_mi, 0, 0] = ea_l_yedek
    k_local[model.capraz_mi, 0, 6] = -ea_l_yedek
    k_local[model.capraz_mi, 6, 0] = -ea_l_yedek
    k_local[model.capraz_mi, 6, 6] = ea_l_yedek

    # Sayısal kararlılık: Sadece mafsallı çubukların bağlandığı düğümlerde
    # dönme rijitliği sıfır kalıp matrisi tekil (singular) yapmasın diye
    # burulma/eğilme köşegenlerine ihmal edilebilir mikro rijitlik ekle
    aktif_olmayan_indeksler = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    k_local[
        np.ix_(model.capraz_mi, aktif_olmayan_indeksler, aktif_olmayan_indeksler)
    ] = (np.eye(10) * 1e-6)




  return k_local


def global_peklik_olustur(model):
  """Yerel matrisleri global eksene döndürür ve sistem K matrisini oluşturur."""
  k_local = yerel_peklik_matrisleri(model)
  T = model.T

  # Vektörel matris çarpımı: k_global = T^T @ k_local @ T
  # T matrisinin son iki eksenini devirerek (transpose) çarpıyoruz
  k_global_eleman = np.einsum("nji,njk,nkl->nil", T, k_local, T)

  # Global sistem rijitlik matrisi (Assembly)
  K_global = np.zeros((model.toplam_dof, model.toplam_dof), dtype=float)

  # dof_map (N_cubuk, 12) kullanarak satır ve sütun indeks gridlerini oluştur
  satir_indeks = model.dof_map[:, :, None]  # (N_cubuk, 12, 1)
  sutun_indeks = model.dof_map[:, None, :]  # (N_cubuk, 1, 12)

  # Döngüsüz toplama (Assembly)
  np.add.at(K_global, (satir_indeks, sutun_indeks), k_global_eleman)

  return K_global, k_local


