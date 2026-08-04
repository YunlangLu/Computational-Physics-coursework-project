import numpy as np
import pandas as pd
import scipy.optimize as optimize
from scipy.stats import norm, chi2
import emcee
import corner
import matplotlib.pyplot as plt

def breit_wigner_signal(E, M, Gamma, sigma_0):
    """
    计算非相对论近似下的 Breit-Wigner 共振峰信号截面。

    在质心能量 E 附近，由 s 沟道产生的共振态截面可描述为 Breit-Wigner 线型。
    该函数给出纯信号截面大小。

    参数:
    ----------
    E : float or numpy.ndarray
        质心系能量 (Center-of-mass energy)，单位: GeV。
    M : float
        共振态粒子的质量 (Mass of the resonance)，单位: GeV。
    Gamma : float
        共振态粒子的衰变宽度 (Decay width)，单位: GeV。
    sigma_0 : float
        共振峰顶处的截面最大值 (Peak cross section)，单位: pb。

    返回:
    -------
    sigma_bw : float or numpy.ndarray
        在能量 E 处的 Breit-Wigner 信号截面，单位: pb。
    """
    numerator = M**2 * Gamma**2
    denominator = (E**2 - M**2)**2 + M**2 * Gamma**2
    return sigma_0 * numerator / denominator

def background_cross_section(E, a, b, E_ref):
    """
    计算连续谱本底截面。

    采用在参考能量点 E_ref 附近展开的一阶多项式作为本底模型。
    这有助于降低拟合参数 a 和 b 之间的统计相关性。

    参数:
    ----------
    E : float or numpy.ndarray
        质心系能量，单位: GeV。
    a : float
        在参考能量 E_ref 处的本底截面，单位: pb。
    b : float
        本底截面随能量的线性变化率，斜率，单位: pb / GeV。
    E_ref : float
        参考能量点，通常选择为扫描能量区间的中心值，单位: GeV。

    返回:
    -------
    sigma_bkg : float or numpy.ndarray
        在能量 E 处的本底截面，单位: pb。
    """
    return a + b * (E - E_ref)

def total_cross_section(E, M, Gamma, sigma_0, a, b, E_ref):
    """
    计算总反应截面 (信号 + 本底)。

    参数:
    ----------
    E : float or numpy.ndarray
        质心系能量，单位: GeV。
    M : float
        共振态质量，单位: GeV。
    Gamma : float
        共振态宽度，单位: GeV。
    sigma_0 : float
        信号截面峰值，单位: pb。
    a : float
        本底截面常数项，单位: pb。
    b : float
        本底截面斜率，单位: pb / GeV。
    E_ref : float
        参考能量点，单位: GeV。

    返回:
    -------
    sigma_tot : float or numpy.ndarray
        在能量 E 处的总反应截面，单位: pb。
    """
    sig = breit_wigner_signal(E, M, Gamma, sigma_0)
    bkg = background_cross_section(E, a, b, E_ref)
    return sig + bkg

def expected_events(E, luminosity, efficiency, M, Gamma, sigma_0, a, b, E_ref):
    """
    计算预期观察到的事例数。

    预期事例数等于总截面乘以积分亮度和探测效率。

    参数:
    ----------
    E : float or numpy.ndarray
        质心系能量，单位: GeV。
    luminosity : float or numpy.ndarray
        积分亮度，单位: pb^-1。
    efficiency : float or numpy.ndarray
        探测器对信号和本底的接受度及重建效率，无量纲 (0~1)。
    M, Gamma, sigma_0, a, b : float
        物理模型参数。
    E_ref : float
        参考能量，单位: GeV。

    返回:
    -------
    n_exp : float or numpy.ndarray
        理论预期的观察事例数。
    """
    sigma_tot = total_cross_section(E, M, Gamma, sigma_0, a, b, E_ref)
    return sigma_tot * luminosity * efficiency

def chi2_loss(params, E, sigma_obs, sigma_err, E_ref):
    """
    计算拟合的加权卡方损失函数值。

    参数:
    ----------
    params : tuple or list
        参数列表 (M, Gamma, sigma_0, a, b)。
    E : numpy.ndarray
        质心系能量数组，单位: GeV。
    sigma_obs : numpy.ndarray
        测量的截面数组，单位: pb。
    sigma_err : numpy.ndarray
        测量截面的统计误差数组，单位: pb。
    E_ref : float
        参考能量，单位: GeV。

    返回:
    -------
    chi2 : float
        卡方值，无量纲。
    """
    M, Gamma, sigma_0, a, b = params
    sigma_theory = total_cross_section(E, M, Gamma, sigma_0, a, b, E_ref)
    residual = (sigma_obs - sigma_theory) / sigma_err
    return np.sum(residual**2)

def nll_poisson(params, E, luminosity, efficiency, n_obs, E_ref):
    """
    计算泊松计数的负对数似然 (NLL)。

    在事例数较少的能点，泊松分布不能简单近似为高斯分布。
    此时最小化 NLL 是更严谨的参数推断方法。

    参数:
    ----------
    params : tuple or list
        参数列表 (M, Gamma, sigma_0, a, b)。
    E : numpy.ndarray
        能量数组，单位: GeV。
    luminosity : numpy.ndarray
        积分亮度数组，单位: pb^-1。
    efficiency : numpy.ndarray
        效率数组，无量纲。
    n_obs : numpy.ndarray
        实验观测的事例数，整数计数。
    E_ref : float
        参考能量，单位: GeV。

    返回:
    -------
    nll : float
        负对数似然值。若预期事例数有非正数，返回无穷大。
    """
    M, Gamma, sigma_0, a, b = params
    mu = expected_events(E, luminosity, efficiency, M, Gamma, sigma_0, a, b, E_ref)
    if np.any(mu <= 0):
        return np.inf
    # 忽略常数项的 log-likelihood: log(Poisson(n|mu)) = n*log(mu) - mu - log(n!)
    ll = np.sum(n_obs * np.log(mu) - mu)
    return -ll

def fit_least_squares(E, sigma_obs, sigma_err, p0, E_ref):
    """
    执行基于最小二乘法的拟合 (Least Squares Fit)。

    参数:
    ----------
    E, sigma_obs, sigma_err : numpy.ndarray
        输入数据。
    p0 : list
        初始参数猜测 [M, Gamma, sigma_0, a, b]。
    E_ref : float
        参考能量。

    返回:
    -------
    dict
        包含最优参数、协方差矩阵和参数误差的字典。
    """
    def model_func(E_val, M, Gamma, sigma_0, a, b):
        return total_cross_section(E_val, M, Gamma, sigma_0, a, b, E_ref)
    
    popt, pcov = optimize.curve_fit(
        model_func, E, sigma_obs, p0=p0, sigma=sigma_err, absolute_sigma=True,
        bounds=([0, 0, 0, -np.inf, -np.inf], [np.inf, np.inf, np.inf, np.inf, np.inf]),
        maxfev=10000
    )
    perr = np.sqrt(np.diag(pcov))
    return {'popt': popt, 'pcov': pcov, 'perr': perr}

def fit_mle(E, luminosity, efficiency, n_obs, p0, E_ref):
    """
    执行泊松最大似然估计拟合 (Maximum Likelihood Estimation)。

    参数:
    ----------
    E, luminosity, efficiency, n_obs : numpy.ndarray
        输入数据。
    p0 : list
        初始参数猜测 [M, Gamma, sigma_0, a, b]。
    E_ref : float
        参考能量。

    返回:
    -------
    dict
        包含最优参数的字典。由于优化器的Hessian计算可能不准确，暂不返回严格误差。
    """
    res = optimize.minimize(
        nll_poisson, p0, args=(E, luminosity, efficiency, n_obs, E_ref),
        method='L-BFGS-B',
        bounds=[(2.0, 4.0), (0.001, 0.5), (0, 10000), (0, 10000), (-500, 500)]
    )
    return {'popt': res.x, 'success': res.success, 'nll': res.fun}

def log_prior(params):
    """
    MCMC 使用的对数先验概率 (Log Prior)。
    给定弱信息的均匀先验。
    """
    M, Gamma, sigma_0, a, b = params
    if 2.0 < M < 4.0 and 0.001 < Gamma < 0.5 and 0 < sigma_0 < 10000 and 0 < a < 10000 and -500 < b < 500:
        return 0.0
    return -np.inf

def log_posterior(params, E, luminosity, efficiency, n_obs, E_ref):
    """
    计算后验概率对数。Log(Posterior) ~ Log(Likelihood) + Log(Prior)
    """
    lp = log_prior(params)
    if not np.isfinite(lp):
        return -np.inf
    # 似然的对数为 -NLL
    ll = -nll_poisson(params, E, luminosity, efficiency, n_obs, E_ref)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll

def evaluate_goodness_of_fit(E, sigma_obs, sigma_err, M, Gamma, sigma_0, a, b, E_ref):
    """
    计算拟合优度，包含 chi2/ndf, p-value，以及 pull 残差。
    """
    sigma_theory = total_cross_section(E, M, Gamma, sigma_0, a, b, E_ref)
    pull = (sigma_obs - sigma_theory) / sigma_err
    chi2_val = np.sum(pull**2)
    ndf = len(E) - 5
    p_value = chi2.sf(chi2_val, ndf)
    return {
        'chi2': chi2_val,
        'ndf': ndf,
        'chi2_ndf': chi2_val / ndf,
        'p_value': p_value,
        'pull': pull,
        'sigma_theory': sigma_theory
    }

def plot_publication_results(E, sigma_obs, sigma_err, popt, E_ref, output_path=None):
    """
    出版级可视化展示：拟合曲线、信号/本底分量、残差Pull图。
    """
    M, Gamma, sigma_0, a, b = popt
    
    E_fine = np.linspace(E.min() - 0.05, E.max() + 0.05, 500)
    sig_fine = breit_wigner_signal(E_fine, M, Gamma, sigma_0)
    bkg_fine = background_cross_section(E_fine, a, b, E_ref)
    tot_fine = sig_fine + bkg_fine
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    # 主图
    ax1.errorbar(E, sigma_obs, yerr=sigma_err, fmt='o', color='k', label='Data', capsize=3, markersize=5)
    ax1.plot(E_fine, tot_fine, 'r-', linewidth=2, label='Total Fit')
    ax1.plot(E_fine, bkg_fine, 'b--', linewidth=1.5, label='Background')
    ax1.fill_between(E_fine, bkg_fine, tot_fine, color='r', alpha=0.1, label='Signal (BW)')
    
    ax1.set_ylabel(r'Cross Section $\sigma$ [pb]', fontsize=14)
    ax1.legend(fontsize=12, loc='upper right')
    ax1.tick_params(axis='both', which='major', labelsize=12)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # 子图 (Pull)
    gof = evaluate_goodness_of_fit(E, sigma_obs, sigma_err, *popt, E_ref)
    pull = gof['pull']
    
    ax2.axhline(0, color='r', linestyle='-')
    ax2.axhline(1, color='gray', linestyle='--')
    ax2.axhline(-1, color='gray', linestyle='--')
    ax2.axhline(2, color='gray', linestyle=':', alpha=0.5)
    ax2.axhline(-2, color='gray', linestyle=':', alpha=0.5)
    
    ax2.plot(E, pull, 'ko', markersize=5)
    
    ax2.set_xlabel(r'Center-of-mass Energy $E$ [GeV]', fontsize=14)
    ax2.set_ylabel('Pull', fontsize=14)
    ax2.set_ylim(-3.5, 3.5)
    ax2.tick_params(axis='both', which='major', labelsize=12)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    return fig, (ax1, ax2)

def test_toy_data():
    """单元测试，验证简单伪数据上的收敛性。"""
    np.random.seed(42)
    E = np.linspace(3.0, 3.2, 10)
    E_ref = np.mean(E)
    # True params
    p_true = [3.096, 0.05, 15.0, 5.0, -1.0]
    lumi = 100.0
    eff = 0.5
    sigma_true = total_cross_section(E, *p_true, E_ref)
    n_exp = sigma_true * lumi * eff
    n_obs = np.random.poisson(n_exp)
    sigma_obs = n_obs / (lumi * eff)
    sigma_err = np.sqrt(n_obs) / (lumi * eff)
    
    # Replace zeros error
    sigma_err[sigma_err == 0] = 1.0 / (lumi * eff)
    
    p0 = [3.1, 0.04, 10.0, 4.0, 0.0]
    res = fit_least_squares(E, sigma_obs, sigma_err, p0, E_ref)
    
    diff = np.abs(np.array(res['popt']) - np.array(p_true))
    # Test if recovered M and Gamma are reasonable close
    assert diff[0] < 0.05, "Mass fit deviated too much on toy data!"
    assert diff[1] < 0.05, "Width fit deviated too much on toy data!"
    print("Unit test passed: Toy data successfully fitted.")
    return True
