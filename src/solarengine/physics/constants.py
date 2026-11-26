G = 6.67430e-11 # https://physics.nist.gov/cuu/pdf/JPCRD2022CODATA.pdf 44
AU = 149_597_870_700 # https://syrte.obspm.fr/IAU_resolutions/Res_IAU2012_B2.pdf
DAY = 86_400.0
HOUR = 3_600.0
YEAR = 365.25 * DAY # https://ru.wikipedia.org/wiki/Юлианский_год_(астрономия)


# https://ssd.jpl.nasa.gov/astro_par.html
GM_EARTH = 398600.435507 * 10**9
GM_MOON = 4902.800118 * 10**9
GM_SUN = 1.32712440041279419 * 10**20

M_EARTH = GM_EARTH / G
M_SUN = GM_SUN / G