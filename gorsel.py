import matplotlib.pyplot as plt
import numpy as np


def modeli_ciz(model, deformasyon=None, olcek=50.0):
  """Yapıyı 3 boyutlu çizer. Çerçeve elemanlarını mavi, çaprazları kırmızı kesikli,

  düğüm ve çubuk numaralarını etiket olarak gösterir.
  """
  fig = plt.figure(figsize=(10, 8))
  ax = fig.add_subplot(111, projection="3d")

  koord = model.koordinatlar

  # 1. Çubukları Çiz
  for i in range(model.cubuk_sayisi):
    p1 = koord[model.elemanlar[i, 0]]
    p2 = koord[model.elemanlar[i, 1]]

    # Çapraz ve çerçeve ayrımı
    if model.capraz_mi[i]:
      renk, stil, kalinlik = "crimson", "--", 1.8
      etiket = "Çapraz (Mafsallı)" if i == np.where(model.capraz_mi)[0][0] else ""
    else:
      renk, stil, kalinlik = "royalblue", "-", 2.5
      etiket = "Çerçeve (Rijit)" if i == np.where(~model.capraz_mi)[0][0] else ""

    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        [p1[2], p2[2]],
        color=renk,
        linestyle=stil,
        linewidth=kalinlik,
        label=etiket,
    )

    # Çubuk orta noktasına çubuk numarasını yaz
    orta = (p1 + p2) / 2.0
    ax.text(
        orta[0],
        orta[1],
        orta[2],
        f"Ç{model.cubuk_nolari[i]}",
        color="darkgreen",
        fontsize=9,
        fontweight="bold",
    )

  # 2. Düğüm Noktalarını ve Numaralarını Çiz
  mesnetli_mi = np.any(model.mesnetler == 1, axis=1)

  # Mesnetli düğümler (Kırmızı üçgen), Serbest düğümler (Siyah nokta)
  ax.scatter(
      koord[mesnetli_mi, 0],
      koord[mesnetli_mi, 1],
      koord[mesnetli_mi, 2],
      color="red",
      marker="^",
      s=90,
      label="Mesnet",
  )
  ax.scatter(
      koord[~mesnetli_mi, 0],
      koord[~mesnetli_mi, 1],
      koord[~mesnetli_mi, 2],
      color="black",
      marker="o",
      s=50,
      label="Serbest Düğüm",
  )

  for idx, (x, y, z) in enumerate(koord):
    ax.text(
        x,
        y,
        z + 0.12,
        f"D{model.dugum_nolari[idx]}",
        color="black",
        fontsize=10,
        fontweight="bold",
    )

  # 3. İsteğe Bağlı: Deforme Olmuş Şekli Çiz (Analiz Sonrası)
  if deformasyon is not None:
    def_koord = koord + deformasyon[:, :3] * olcek
    for i in range(model.cubuk_sayisi):
      p1 = def_koord[model.elemanlar[i, 0]]
      p2 = def_koord[model.elemanlar[i, 1]]
      ax.plot(
          [p1[0], p2[0]],
          [p1[1], p2[1]],
          [p1[2], p2[2]],
          color="orange",
          linestyle=":",
          linewidth=2.0,
          label=f"Deforme (x{int(olcek)})" if i == 0 else "",
      )

  # Eksen Oranlarını Eşitle (Geometrinin basık görünmemesi için)
  max_aralik = np.ptp(koord, axis=0).max() / 2.0
  orta_nokta = koord.mean(axis=0)
  ax.set_xlim(orta_nokta[0] - max_aralik, orta_nokta[0] + max_aralik)
  ax.set_ylim(orta_nokta[1] - max_aralik, orta_nokta[1] + max_aralik)
  ax.set_zlim(0, orta_nokta[2] + max_aralik)

  ax.set_xlabel("X [m]")
  ax.set_ylabel("Y [m]")
  ax.set_zlabel("Z [m]")
  ax.set_title("3B Yapı Modeli ve Eleman Bağlantıları")
  ax.legend(loc="upper right")
  plt.tight_layout()
  plt.show()
