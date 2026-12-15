import argparse # biblioteka odczyt argumentów z terminala
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET # czytanie plików XML
 
import numpy as np
import rasterio as rio
from rasterio.enums import Resampling # przeliczanie obrazu, uśrednianie
from rasterio.vrt import WarpedVRT 
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy.ndimage import minimum_filter, sobel, uniform_filter # minimum, zmiany jasności, średnia
 
 
KATALOG = Path(__file__).resolve().parent
BBOX = (18.43, 51.98, 18.77, 52.12)  # W, S, E, N w WGS 84
PROG = 0.55
PROG_NDVI = 0.48
 
 # wyszukiwanie pliku
def jeden(folder, wzorzec):
    pliki = sorted(folder.glob(wzorzec))
    if len(pliki) != 1:
        raise ValueError(f"W {folder} szukam {wzorzec}. Znaleziono {len(pliki)}.")
    return pliki[0]
 

 # które kolumny i wiersze zdjęcia obejmują BBOX
def okno_rastra(granice, transformacja, zapas=0):
    okno = from_bounds(*granice, transform=transformacja) # rasterio, położenie i rozmiar w pikselach
    x = int(np.floor(okno.col_off)) - zapas
    y = int(np.floor(okno.row_off)) - zapas
    x2 = int(np.ceil(okno.col_off + okno.width)) + zapas
    y2 = int(np.ceil(okno.row_off + okno.height)) + zapas
    return Window(x, y, x2 - x, y2 - y)
 
 
def indeks(a, b):
    a = np.maximum(a, 0)
    b = np.maximum(b, 0)
    suma = a + b
    return np.divide(a - b, suma, out=np.full_like(a, np.nan), where=suma > 1e-6)
 
 
def skala(wartosc, minimum, maksimum):
    return np.clip((wartosc - minimum) / (maksimum - minimum), 0, 1)
 
 
def tekstura_planet(folder, siatka):
    wynik = []
    for y in range(0, siatka["height"], 180): # pas 180 px -> 20 m
        wysokosc = min(180, siatka["height"] - y)
        zakres = Window(0, y, siatka["width"], wysokosc)
        transformacja = rio.windows.transform(zakres, siatka["transform"])
        pas = dict(siatka, height=wysokosc, transform=transformacja)
        granice = rio.transform.array_bounds(wysokosc, pas["width"], transformacja)
        wynik.append(tekstura_planet_pas(folder, granice, pas))
    return np.concatenate(wynik)
 
 # jeden pas mapy 
def tekstura_planet_pas(folder, granice, siatka):
    obraz = jeden(folder, "*_AnalyticMS_SR_8b.tif")
    maska = obraz.with_name(obraz.name.replace("_AnalyticMS_SR_8b.tif", "_udm2.tif"))
    with rio.open(obraz) as src, rio.open(maska) as udm:
        if (src.crs, src.transform, src.shape) != (udm.crs, udm.transform, udm.shape):
            raise ValueError("Obraz PlanetScope i maska UDM2 mają różne siatki.")
        if not np.allclose(src.res, (3, 3), atol=0.1):
            raise ValueError("W tym projekcie oczekuję obrazu PlanetScope z pikselem 3 m.")
        granice_ps = transform_bounds(siatka["crs"], src.crs, *granice)
        okno = okno_rastra(granice_ps, src.transform, zapas=24)
        transformacja = src.window_transform(okno)
        crs_ps = src.crs
        dane = src.read((6, 4, 2, 8), window=okno, boundless=True, fill_value=0)
        czysty, flagi = udm.read((1, 8), window=okno, boundless=True, fill_value=0)
 
    poprawne = (czysty == 1) & (flagi == 0) & (dane > 0).all(axis=0)
    r, g, b, nir = dane.astype("float32") / 10000.0
    jasnosc = (r + g + b) / 3
    ndvi = indeks(nir, r)
    struktura = struktura_krawedzi(jasnosc, poprawne, ndvi, bok=17)
    return przenies_teksture(struktura, transformacja, crs_ps, siatka)
 
 
def przenies_teksture(odchylenie, transformacja, crs, siatka):
    ksztalt = (siatka["height"], siatka["width"])
    opcje = dict(
        src_transform=transformacja, src_crs=crs,
        dst_transform=siatka["transform"], dst_crs=siatka["crs"],
        dst_nodata=np.nan, resampling=Resampling.average,
    )
    pokrycie = np.full(ksztalt, np.nan, dtype="float32")
    wynik = np.full(ksztalt, np.nan, dtype="float32")
    reproject(np.isfinite(odchylenie).astype("float32"), pokrycie, **opcje)
    reproject(odchylenie, wynik, src_nodata=np.nan, **opcje)
    wynik[~np.isfinite(pokrycie) | (pokrycie < 0.8)] = np.nan
    return wynik
 
 
def struktura_krawedzi(jasnosc, poprawne, ndvi, bok):
    filtr = dict(size=bok, mode="constant", cval=0)
    # Okno pochodnej musi omijać chmury, brzeg sceny i silną roślinność.
    maska = poprawne & (ndvi < 0.55)
    krawedzie = minimum_filter(maska, size=3, mode="constant")
    # Logarytm zamienia różnicę bezwzględną na zmianę względną jasności.
    log_rgb = np.log(0.04 + np.where(poprawne, np.maximum(jasnosc, 0), 0))
    gx = np.where(krawedzie, sobel(log_rgb, axis=1) / 8, 0)
    gy = np.where(krawedzie, sobel(log_rgb, axis=0) / 8, 0)
    a = uniform_filter(gx * gx, **filtr)
    b = uniform_filter(gy * gy, **filtr)
    c = uniform_filter(gx * gy, **filtr)
    # Mniejsza wartość własna tensora mierzy kontrast w drugim kierunku.
    struktura = np.sqrt(np.maximum((a + b - np.hypot(a - b, 2 * c)) / 2, 0))
    struktura[~poprawne] = np.nan
    return struktura
 
 
def main():
    parser = argparse.ArgumentParser(description="Regułowa mapa obszarów zabudowanych w okolicach Turku.")
    parser.add_argument("--dane", type=Path, default=KATALOG,
                        help="Folder zawierający .SAFE oraz Turek_20250614_PS")
    args = parser.parse_args()
    safe = jeden(args.dane, "S2*_MSIL2A_*.SAFE")
    folder_planet = args.dane / "Turek_20250614_PS" / "PSScene"
 
    pliki = {
        kanal: jeden(safe, f"GRANULE/*/IMG_DATA/R{metry}m/*_{kanal}_{metry}m.jp2")
        for kanal, metry in (("B02", 10), ("B03", 10), ("B04", 10), ("B08", 10), ("B11", 20), ("SCL", 20))
    }
 
    # Układ współrzędnych i siatkę 20 m bierzemy z B11 Sentinel-2.
    with rio.open(pliki["B11"]) as src:
        granice = transform_bounds("EPSG:4326", src.crs, *BBOX)
        okno = okno_rastra(granice, src.transform)
        siatka = dict(crs=src.crs, transform=src.window_transform(okno),
                     width=int(okno.width), height=int(okno.height))
 
    tagi = list(ET.parse(safe / "MTD_MSIL2A.xml").getroot().iter())
    skala_s2 = float(next(t.text for t in tagi
                          if t.tag.split("}")[-1] == "BOA_QUANTIFICATION_VALUE"))
    offsety = {int(t.attrib["band_id"]): float(t.text) for t in tagi
               if t.tag.split("}")[-1] == "BOA_ADD_OFFSET"}
 
    def odczytaj(kanal, metoda, cel=siatka):
        with rio.open(pliki[kanal]) as src, WarpedVRT(
            src, **cel, src_nodata=0, nodata=np.nan,
            dtype="float32", resampling=metoda,
        ) as vrt:
            return vrt.read(1)
 
    # Numery 3, 7 i 11 to identyfikatory kanałów B04, B08 i B11 w XML.
    czerwony, nir, swir = (
        (odczytaj(kanal, Resampling.average) + offsety[numer]) / skala_s2
        for kanal, numer in (("B04", 3), ("B08", 7), ("B11", 11))
    )
    zielony = (odczytaj("B03", Resampling.average) + offsety[2]) / skala_s2
    niebieski = (odczytaj("B02", Resampling.average) + offsety[1]) / skala_s2
    ndvi = indeks(nir, czerwony)
    mndwi = indeks(zielony, swir)
    bsi = indeks(np.maximum(swir, 0) + np.maximum(czerwony, 0),
                 np.maximum(nir, 0) + np.maximum(niebieski, 0))
    scl = odczytaj("SCL", Resampling.nearest)
    struktura_ps = tekstura_planet(folder_planet, siatka)
 
    # Poza sceną PlanetScope liczymy tę samą cechę z pikseli Sentinel-2 10 m.
    with rio.open(pliki["B02"]) as src:
        okno_10 = okno_rastra(granice, src.transform, zapas=8)
        siatka_10 = dict(crs=src.crs, transform=src.window_transform(okno_10),
                         width=int(okno_10.width), height=int(okno_10.height))
    b10, g10, r10, n10 = (
        (odczytaj(kanal, Resampling.nearest, siatka_10) + offsety[numer]) / skala_s2
        for kanal, numer in (("B02", 1), ("B03", 2), ("B04", 3), ("B08", 7))
    )
    jasnosc_10 = (b10 + g10 + r10) / 3
    scl_10 = odczytaj("SCL", Resampling.nearest, siatka_10)
    poprawne_10 = np.isfinite(jasnosc_10) & np.isin(scl_10, (4, 5))
    struktura_s2 = przenies_teksture(
        struktura_krawedzi(jasnosc_10, poprawne_10, indeks(n10, r10), bok=5),
        siatka_10["transform"], siatka_10["crs"], siatka,
    )
    planet_dostepny = np.isfinite(struktura_ps)
    sygnal_struktury = np.where(planet_dostepny, skala(struktura_ps, 0.016, 0.046),
                                skala(struktura_s2, 0.024, 0.075))
 
    jakosc = np.isin(scl, (4, 5, 6))
    rosliny = ndvi >= PROG_NDVI
    woda = (scl == 6) | ((mndwi > 0.15) & (nir < 0.12))
    wykluczone = rosliny | woda
    dane = np.isfinite(sygnal_struktury) & np.isfinite(ndvi) & np.isfinite(bsi) & np.isfinite(mndwi)
    dobre = jakosc & (wykluczone | dane)
    kandydaci = jakosc & ~wykluczone & dane
 
    # BSI może lekko obniżyć wynik, ale sam nie odrzuca zabudowy.
    wynik = sygnal_struktury * (1 - 0.18 * skala(bsi, 0.00, 0.25))
    wynik[dobre & wykluczone] = 0
    mocne = kandydaci & (wynik >= PROG)
    gestosc = uniform_filter((kandydaci & (wynik >= 0.35)).astype("float32"),
                              size=7, mode="constant")
    sasiedztwo = kandydaci & (wynik >= 0.35) & (gestosc >= 0.35)
    klasy = np.full(wynik.shape, 255, dtype="uint8")
    klasy[dobre] = (mocne | sasiedztwo)[dobre].astype("uint8")
    wynik[~dobre] = -9999
 
    data = datetime.now().strftime("%Y%m%d_%H%M%S")
    katalog = KATALOG / f"wynik_Turek_maski_{data}"
    katalog.mkdir()
    opcje = dict(driver="GTiff", count=1, compress="deflate", **siatka)
 
    with rio.open(katalog / "zabudowa.tif", "w", dtype="uint8", nodata=255,
                  **opcje) as dst:
        dst.write(klasy, 1)
        dst.update_tags(prog_wysoki=PROG, sasiedztwo_m=140, prog_ndvi=PROG_NDVI)
        dst.write_colormap(1, {0: (230, 232, 218, 255), 1: (190, 34, 40, 255)})
 
    with rio.open(katalog / "sygnal.tif", "w", dtype="float32", nodata=-9999,
                  **opcje) as dst:
        dst.write(wynik, 1)
 
    zrodlo = np.full(wynik.shape, 255, dtype="uint8")
    zrodlo[kandydaci] = np.where(planet_dostepny[kandydaci], 2, 1)
    with rio.open(katalog / "zrodlo_tekstury.tif", "w", dtype="uint8", nodata=255,
                  **opcje) as dst:
        dst.write(zrodlo, 1)
        dst.write_colormap(1, {1: (236, 163, 69, 255), 2: (60, 134, 190, 255)})
        dst.update_tags(legenda="1 = Sentinel-2, 2 = PlanetScope")
 
    maska = np.full(wynik.shape, 255, dtype="uint8")
    maska[dobre] = 0
    maska[dobre & rosliny] = 1
    maska[dobre & woda] = 2
    with rio.open(katalog / "maska_roslin_i_wody.tif", "w", dtype="uint8", nodata=255,
                  **opcje) as dst:
        dst.write(maska, 1)
        dst.write_colormap(1, {0: (232, 232, 220, 255), 1: (43, 123, 68, 255),
                               2: (54, 123, 183, 255)})
        dst.update_tags(legenda="0 = pozostaly teren, 1 = roslinnosc, 2 = woda")
 
    print(f"Wynik zapisany w: {katalog}")
    print(f"Pokrycie: {dobre.mean():.1%}. Piksele z progu: {mocne.sum():,}.")
    print(f"Tekstura Sentinel-2 użyta w {(zrodlo == 1).sum():,} pikselach.")
    print(f"Piksele dodane dzięki sąsiedztwu: {(sasiedztwo & ~mocne).sum():,}.")
 
 
if __name__ == "__main__":
    main()