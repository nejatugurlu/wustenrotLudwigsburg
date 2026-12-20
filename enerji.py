import numpy as np
from scipy.optimize import minimize

def enerji_ile_coz(model, K_global, F_global, k_local, f_fef_local):
  """Toplam Potansiyel Enerjiyi (Pi = 0.5 * U^T * K * U - U^T * F) minimize ederek

  deplasmanları ve çubuk iç kuvvetlerini (EFEM) hesaplar.
  """
  tutulu_maske = model.mesnetler.flatten() == 1
  serbest_dof = np.where(~tutulu_maske)[0]

  K_ff = K_global[np.ix_(serbest_dof, serbest_dof)]
  F_f = F_global[serbest_dof]

  # Sayısal ölçekleme (Büyük K değerlerinde optimizasyonun hızlı yakınsaması için)
  olcek = np.max(np.abs(np.diag(K_ff)))
  K_norm = K_ff / olcek
  F_norm = F_f / olcek

  # Amaç Fonksiyonu: Toplam Potansiyel Enerji (Pi)
  def potansiyel_enerji(u_f):
    return 0.5 * np.dot(u_f, K_norm @ u_f) - np.dot(u_f, F_norm)

  # Analitik Gradyan (Türev vektörü: dPi/dU = K*U - F)
  def enerji_gradyani(u_f):
    return K_norm @ u_f - F_norm

  u_baslangic = np.zeros(len(serbest_dof), dtype=float)

  # Enerji Minimizasyonu (BFGS algoritması)
  sonuc = minimize(
      potansiyel_enerji,
      u_baslangic,
      method="BFGS",
      jac=enerji_gradyani,
      options={"gtol": 1e-12, "maxiter": 10000},
  )

  # Global deplasman vektörüne yerleştir
  U_global = np.zeros(model.toplam_dof, dtype=float)
  U_global[serbest_dof] = sonuc.x

  # Çubuk yerel uç kuvvetlerini hesapla (EFEM Kuvvetleri)
  u_cubuk_global = U_global[model.dof_map]
  u_cubuk_local = np.einsum("nij,nj->ni", model.T, u_cubuk_global)
  f_cubuk_efem = np.einsum("nij,nj->ni", k_local, u_cubuk_local) + f_fef_local

  if np.any(model.capraz_mi):
    moment_kesme_indeksleri = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
    f_cubuk_efem[np.ix_(model.capraz_mi, moment_kesme_indeksleri)] = 0.0

  # Sistemin minimum potansiyel enerji değerini (kNm) de bilgi olarak döndürelim
  min_enerji = sonuc.fun * olcek
  return f_cubuk_efem, min_enerji
