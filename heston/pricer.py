import numpy as np
from .params import HestonParams
from .black_scholes import BlackScholes


class HestonPricer:
    """
    Pricing semi-analytique du modele de Heston.
    Formulation stable d'Albrecher et al. (2007).

    Integration trapezoidale a pas fixe. La borne superieure depend de la
    maturite : la fonction caracteristique decroit lentement quand T est petit,
    et une borne fixe tronque les prix des options courtes.
    """

    def __init__(self, S0: float, r: float, q: float = 0.0,
                 du: float = 0.2, u_max: float = 100.0,
                 u_cap: float = 3200.0, tail_tol: float = 1e-7):
        self.S0 = S0
        self.r = r
        self.q = q
        self.du = du
        self.u_max = u_max        # borne de depart
        self.u_cap = u_cap        # borne maximale
        self.tail_tol = tail_tol  # module de l'integrande tolere a la borne

    def _grid(self, T: float, params: HestonParams):
        """Grille et fonctions caracteristiques, bornes doublees jusqu'a tail_tol."""
        u_max = self.u_max
        while u_max < self.u_cap:
            end = np.array([u_max])
            tail = max(
                abs(self._characteristic_function(end, T, params, j)[0]) / u_max
                for j in (1, 2)
            )
            if tail < self.tail_tol:
                break
            u_max *= 2
        u = np.arange(1e-8, u_max + self.du, self.du)
        f1 = self._characteristic_function(u, T, params, j=1)
        f2 = self._characteristic_function(u, T, params, j=2)
        return u, f1, f2

    def _characteristic_function(self, u: np.ndarray, T: float,
                                  params: HestonParams, j: int) -> np.ndarray:
        """
        Fonction caracteristique de Heston (formulation stable).
        j=1 pour P1 (mesure spot), j=2 pour P2 (mesure forward).
        """
        v0, kappa, theta, sigma, rho = (
            params.v0, params.kappa, params.theta, params.sigma, params.rho
        )

        if j == 1:
            b = kappa - rho * sigma
            uj = 0.5
        else:
            b = kappa
            uj = -0.5

        a = kappa * theta
        iu = 1j * u

        d = np.sqrt((rho * sigma * iu - b)**2 - sigma**2 * (2 * uj * iu - u**2))
        g = (b - rho * sigma * iu - d) / (b - rho * sigma * iu + d)

        exp_dT = np.exp(-d * T)

        C = (self.r - self.q) * iu * T + (a / sigma**2) * (
            (b - rho * sigma * iu - d) * T
            - 2.0 * np.log((1.0 - g * exp_dT) / (1.0 - g))
        )
        D = ((b - rho * sigma * iu - d) / sigma**2) * (
            (1.0 - exp_dT) / (1.0 - g * exp_dT)
        )

        return np.exp(C + D * v0 + iu * np.log(self.S0))

    def call_price(self, K: float, T: float, params: HestonParams) -> float:
        """Prix d'un call europeen via inversion de Fourier."""
        return float(self.call_prices_vectorized(np.array([K]), np.array([T]), params)[0])

    def call_prices_vectorized(self, strikes: np.ndarray,
                                maturities: np.ndarray,
                                params: HestonParams) -> np.ndarray:
        """Prix de plusieurs calls (une grille par maturite, boucle sur K)."""
        prices = np.zeros(len(strikes))
        for T in np.unique(maturities):
            u, f1, f2 = self._grid(T, params)
            for i in np.where(maturities == T)[0]:
                kernel = np.exp(-1j * u * np.log(strikes[i])) / (1j * u)
                P1 = 0.5 + np.trapezoid(np.real(kernel * f1), dx=self.du) / np.pi
                P2 = 0.5 + np.trapezoid(np.real(kernel * f2), dx=self.du) / np.pi
                prices[i] = max(
                    self.S0 * np.exp(-self.q * T) * P1
                    - strikes[i] * np.exp(-self.r * T) * P2,
                    0.0,
                )
        return prices

    def implied_vol(self, K: float, T: float, params: HestonParams) -> float:
        """IV Heston pour un strike/maturite donne."""
        price = self.call_price(K, T, params)
        return BlackScholes.implied_vol(price, self.S0, K, T, self.r, self.q)
