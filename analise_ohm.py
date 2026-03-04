#!/usr/bin/env python3
"""
Análise do Experimento — Lei de Ohm
Laboratório de Física Experimental 2 (NHT3028-15)
UFABC

Método: MMQ ponderado com minimização de chi²
(mesma estrutura do relatório de Momento Magnético)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import os

plt.rcParams.update({
    'font.size': 9,
    'figure.figsize': (3.4, 2.8),
    'figure.dpi': 200,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.linewidth': 0.6,
    'lines.linewidth': 1.0,
    'lines.markersize': 4,
    'errorbar.capsize': 2,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
})

output_dir = './figuras'
os.makedirs(output_dir, exist_ok=True)

# =============================================================================
# FUNCOES AUXILIARES
# =============================================================================

def mmq_ponderado(x, y, sigma_y):
    w = 1.0 / sigma_y**2
    S   = np.sum(w)
    Sx  = np.sum(w * x)
    Sy  = np.sum(w * y)
    Sxx = np.sum(w * x**2)
    Sxy = np.sum(w * x * y)
    Delta = S * Sxx - Sx**2
    a = (S * Sxy - Sx * Sy) / Delta
    b = (Sxx * Sy - Sx * Sxy) / Delta
    sigma_a = np.sqrt(S / Delta)
    sigma_b = np.sqrt(Sxx / Delta)
    residuos = y - (a * x + b)
    chi2 = np.sum((residuos / sigma_y)**2)
    N = len(x)
    chi2_red = chi2 / (N - 2) if N > 2 else np.inf
    ss_res = np.sum(residuos**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return a, b, sigma_a, sigma_b, chi2_red, R2

def transferir_incerteza(sigma_y0, dydx, sigma_x):
    return np.sqrt(sigma_y0**2 + (dydx * sigma_x)**2)

# =============================================================================
# INCERTEZAS DOS INSTRUMENTOS
# =============================================================================

def sigma_V_mult(V, faixa=20):
    if faixa <= 0.2:   return 0.0005*abs(V) + 3*10e-6
    elif faixa <= 2:   return 0.0005*abs(V) + 3*100e-6
    elif faixa <= 20:  return 0.0005*abs(V) + 3*1e-3
    elif faixa <= 200: return 0.0005*abs(V) + 3*10e-3
    else:              return 0.001*abs(V) + 5*100e-3

def sigma_I_mult(I_A, faixa=20):
    if faixa <= 0.02:  return 0.0035*abs(I_A) + 10*1e-6
    elif faixa <= 0.2: return 0.0035*abs(I_A) + 10*10e-6
    elif faixa <= 2:   return 0.008*abs(I_A) + 10*100e-6
    else:              return 0.008*abs(I_A) + 10*1e-3

def sigma_R_mult(R, faixa=200):
    if faixa <= 200:   return 0.001*abs(R) + 20*0.01
    elif faixa <= 2000:return 0.001*abs(R) + 5*0.1
    else:              return 0.001*abs(R) + 5*1

def sigma_V_fonte(V): return 0.0005*abs(V) + 5e-3
def sigma_I_fonte(I): return 0.001*abs(I) + 5e-3

# =============================================================================
# GEOMETRIA DA MOLA
# =============================================================================

largura_fio_cm = np.array([0.130, 0.125, 0.120, 0.125])
d_fio = np.mean(largura_fio_cm)*1e-2
sigma_d_fio = np.std(largura_fio_cm, ddof=1)*1e-2
A_fio = np.pi*(d_fio/2)**2
sigma_A = 2*A_fio*(sigma_d_fio/d_fio)

d_ext = 3.100e-2; d_int = 2.990e-2
d_med = (d_ext+d_int)/2
sigma_d_med = (d_ext-d_int)/2

N_esp = 76
L_esp = np.pi*d_med
sigma_L_esp = np.pi*sigma_d_med
L_tot = N_esp*L_esp
sigma_L_tot = N_esp*sigma_L_esp

print("="*60)
print("GEOMETRIA")
print("="*60)
print(f"d_fio = ({d_fio*100:.4f} +/- {sigma_d_fio*100:.4f}) cm")
print(f"A     = ({A_fio:.4e} +/- {sigma_A:.4e}) m2")
print(f"d_med = ({d_med*100:.3f} +/- {sigma_d_med*100:.3f}) cm")
print(f"L_esp = ({L_esp:.5f} +/- {sigma_L_esp:.5f}) m")
print(f"L_tot = ({L_tot:.4f} +/- {sigma_L_tot:.4f}) m")

# =============================================================================
# METODO I: V x I
# =============================================================================
print("\n"+"="*60)
print("METODO I: V x I")
print("="*60)

V1 = np.array([0.503, 1.042, 1.512, 2.013, 2.531, 3.036, 3.52])
I1 = np.array([0.42, 0.89, 1.29, 1.73, 2.21, 2.56, 2.97])
sV1 = np.array([sigma_V_mult(v,20) for v in V1])
sI1 = np.array([sigma_I_mult(i,20) for i in I1])

a_pre = np.polyfit(I1, V1, 1)[0]
sV1t = transferir_incerteza(sV1, a_pre, sI1)

a1,b1,sa1,sb1,chi1,R21 = mmq_ponderado(I1, V1, sV1t)
rho1 = a1*A_fio/L_tot
srho1 = rho1*np.sqrt((sa1/a1)**2+(sigma_A/A_fio)**2+(sigma_L_tot/L_tot)**2)

print(f"a = R = ({a1:.4f} +/- {sa1:.4f}) Ohm")
print(f"b     = ({b1:.4f} +/- {sb1:.4f}) V")
print(f"chi2_red = {chi1:.2f}, R2 = {R21:.4f}")
print(f"rho1 = ({rho1:.4e} +/- {srho1:.4e}) Ohm.m")

# Tabela
for i in range(len(V1)):
    print(f"  {I1[i]:.3f} & {sI1[i]:.4f} & {V1[i]:.3f} & {sV1[i]:.4f} & {sV1t[i]:.4f}")

# Grafico
fig,(ax1,ax2) = plt.subplots(2,1,figsize=(3.4,4.2),gridspec_kw={'height_ratios':[3,1]},sharex=True)
Ifit = np.linspace(0,max(I1)*1.1,100)
ax1.errorbar(I1,V1,xerr=sI1,yerr=sV1t,fmt='ko',ms=4,capsize=2,label='Dados experimentais')
ax1.plot(Ifit,a1*Ifit+b1,'r-',lw=1,label=f'Ajuste linear ($R^2 = {R21:.4f}$)')
ax1.set_ylabel('Tens\\~ao, $V$ (V)')
ax1.legend(fontsize=7,loc='upper left')
res1 = V1-(a1*I1+b1)
ax2.errorbar(I1,res1,yerr=sV1t,fmt='ko',ms=4,capsize=2)
ax2.axhline(0,color='r',ls='--',lw=0.8)
ax2.set_xlabel('Corrente, $I$ (A)')
ax2.set_ylabel(u'Res\u00edduos (V)')
plt.tight_layout()
plt.savefig(f'{output_dir}/metodo1_VxI.png',bbox_inches='tight')
plt.close()

# =============================================================================
# METODO II: 1/I x L
# =============================================================================
print("\n"+"="*60)
print("METODO II: 1/I x L")
print("="*60)

Vc = 0.566; sVc = sigma_V_fonte(Vc)
I2 = np.array([0.492, 0.599, 0.751, 0.899, 0.935])
esp2 = np.array([0, 15, 30, 45, 60])
espC2 = N_esp - esp2
L2 = espC2*L_esp
sL2 = espC2*sigma_L_esp
sI2 = np.array([sigma_I_mult(i,2) for i in I2])

invI2 = 1.0/I2
sinvI2 = sI2/I2**2

a_pre2 = np.polyfit(L2,invI2,1)[0]
sinvI2t = transferir_incerteza(sinvI2, a_pre2, sL2)

a2,b2,sa2,sb2,chi2,R22 = mmq_ponderado(L2, invI2, sinvI2t)
rho2 = a2*Vc*A_fio
srho2 = rho2*np.sqrt((sa2/a2)**2+(sVc/Vc)**2+(sigma_A/A_fio)**2)

print(f"V_const = ({Vc:.3f} +/- {sVc:.4f}) V")
print(f"a = ({a2:.4f} +/- {sa2:.4f}) 1/(A.m)")
print(f"b = ({b2:.4f} +/- {sb2:.4f}) 1/A")
print(f"chi2_red = {chi2:.2f}, R2 = {R22:.4f}")
print(f"rho2 = ({rho2:.4e} +/- {srho2:.4e}) Ohm.m")

for i in range(len(I2)):
    print(f"  {esp2[i]:2d} & {L2[i]:.3f} & {sL2[i]:.4f} & {I2[i]:.3f} & {invI2[i]:.4f} & {sinvI2t[i]:.4f}")

fig,(ax1,ax2) = plt.subplots(2,1,figsize=(3.4,4.2),gridspec_kw={'height_ratios':[3,1]},sharex=True)
Lf2 = np.linspace(min(L2)*0.85,max(L2)*1.1,100)
ax1.errorbar(L2,invI2,xerr=sL2,yerr=sinvI2t,fmt='ko',ms=4,capsize=2,label='Dados experimentais')
ax1.plot(Lf2,a2*Lf2+b2,'r-',lw=1,label=f'Ajuste linear ($R^2 = {R22:.4f}$)')
ax1.set_ylabel('$1/I$ (A$^{-1}$)')
ax1.legend(fontsize=7)
res2 = invI2-(a2*L2+b2)
ax2.errorbar(L2,res2,yerr=sinvI2t,fmt='ko',ms=4,capsize=2)
ax2.axhline(0,color='r',ls='--',lw=0.8)
ax2.set_xlabel('Comprimento, $\\ell$ (m)')
ax2.set_ylabel(u'Res\u00edduos (A$^{-1}$)')
plt.tight_layout()
plt.savefig(f'{output_dir}/metodo2_invI_vs_L.png',bbox_inches='tight')
plt.close()

# =============================================================================
# METODO III: R x L
# =============================================================================
print("\n"+"="*60)
print("METODO III: R x L")
print("="*60)

R3 = np.array([1.65, 1.16, 0.92, 0.68, 0.49])
esp3 = np.array([0, 15, 30, 45, 60])
espC3 = N_esp - esp3
L3 = espC3*L_esp
sL3 = espC3*sigma_L_esp
sR3 = np.array([sigma_R_mult(r,200) for r in R3])

a_pre3 = np.polyfit(L3,R3,1)[0]
sR3t = transferir_incerteza(sR3, a_pre3, sL3)

a3,b3,sa3,sb3,chi3,R23 = mmq_ponderado(L3, R3, sR3t)
rho3 = a3*A_fio
srho3 = rho3*np.sqrt((sa3/a3)**2+(sigma_A/A_fio)**2)

print(f"a = rho/A = ({a3:.4f} +/- {sa3:.4f}) Ohm/m")
print(f"b         = ({b3:.4f} +/- {sb3:.4f}) Ohm")
print(f"chi2_red  = {chi3:.2f}, R2 = {R23:.4f}")
print(f"rho3 = ({rho3:.4e} +/- {srho3:.4e}) Ohm.m")

for i in range(len(R3)):
    print(f"  {esp3[i]:2d} & {L3[i]:.3f} & {sL3[i]:.4f} & {R3[i]:.2f} & {sR3[i]:.4f} & {sR3t[i]:.4f}")

fig,(ax1,ax2) = plt.subplots(2,1,figsize=(3.4,4.2),gridspec_kw={'height_ratios':[3,1]},sharex=True)
Lf3 = np.linspace(min(L3)*0.85,max(L3)*1.1,100)
ax1.errorbar(L3,R3,xerr=sL3,yerr=sR3t,fmt='ko',ms=4,capsize=2,label='Dados experimentais')
ax1.plot(Lf3,a3*Lf3+b3,'r-',lw=1,label=f'Ajuste linear ($R^2 = {R23:.4f}$)')
ax1.set_ylabel(u'Resist\u00eancia, $R$ ($\\Omega$)')
ax1.legend(fontsize=7)
res3 = R3-(a3*L3+b3)
ax2.errorbar(L3,res3,yerr=sR3t,fmt='ko',ms=4,capsize=2)
ax2.axhline(0,color='r',ls='--',lw=0.8)
ax2.set_xlabel('Comprimento, $\\ell$ (m)')
ax2.set_ylabel(u'Res\u00edduos ($\\Omega$)')
plt.tight_layout()
plt.savefig(f'{output_dir}/metodo3_RxL.png',bbox_inches='tight')
plt.close()

# =============================================================================
# METODO IV: Diodo
# =============================================================================
print("\n"+"="*60)
print("METODO IV: Diodo")
print("="*60)

V4 = np.array([-1, -1.253, -1.7832, -0.2001, -0.299, 0.2221, 0.4235,
               0.50432, 0.6102, 0.6437, 0.704, 0.827, 0.8843, 1.0354])
I4 = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0.0012, 0.0023, 0.0103,
               0.0441, 0.0706, 0.0853])
idx = np.argsort(V4); V4=V4[idx]; I4=I4[idx]

fig,ax = plt.subplots(figsize=(3.4,2.8))
ax.plot(V4,I4*1000,'ko-',ms=4,lw=0.8,label='Dados experimentais')
ax.axhline(0,color='gray',lw=0.4); ax.axvline(0,color='gray',lw=0.4)
ax.set_xlabel(u'Tens\u00e3o, $V$ (V)')
ax.set_ylabel('Corrente, $I$ (mA)')
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(f'{output_dir}/metodo4_diodo.png',bbox_inches='tight')
plt.close()

mask = I4 > 0.0005
if np.sum(mask) >= 2:
    lnI = np.log(I4[mask]); Vp = V4[mask]
    sl,il,_,_,_ = stats.linregress(Vp,lnI)
    V_T = 0.026
    n_d = 1.0/(sl*V_T)
    I_s = np.exp(il)
    print(f"I_s = {I_s:.4e} A")
    print(f"n   = {n_d:.2f}")
    
    fig,ax = plt.subplots(figsize=(3.4,2.8))
    ax.semilogy(Vp,I4[mask]*1000,'ko',ms=5,label='Dados experimentais')
    Vpl = np.linspace(min(Vp),max(Vp)*1.05,100)
    ax.semilogy(Vpl,I_s*np.exp(sl*Vpl)*1000,'r--',lw=1,
                label=f'$I_s = {I_s:.1e}$ A, $n = {n_d:.1f}$')
    ax.set_xlabel(u'Tens\u00e3o, $V$ (V)')
    ax.set_ylabel('Corrente, $I$ (mA)')
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/metodo4_diodo_log.png',bbox_inches='tight')
    plt.close()

# =============================================================================
# COMPARACAO
# =============================================================================
print("\n"+"="*60)
print("COMPARACAO")
print("="*60)
print(f"Met I:   rho = ({rho1:.4e} +/- {srho1:.4e}) Ohm.m")
print(f"Met II:  rho = ({rho2:.4e} +/- {srho2:.4e}) Ohm.m")
print(f"Met III: rho = ({rho3:.4e} +/- {srho3:.4e}) Ohm.m")
print(f"Media:   rho = {np.mean([rho1,rho2,rho3]):.4e} Ohm.m")

fig,ax = plt.subplots(figsize=(3.4,2.8))
rhos = [rho1*1e7, rho2*1e7, rho3*1e7]
sigs = [srho1*1e7, srho2*1e7, srho3*1e7]
ax.errorbar(range(3),rhos,yerr=sigs,fmt='ko',capsize=4,ms=6)
ax.set_xticks(range(3))
ax.set_xticklabels(['I\n($V \\times I$)','II\n($1/I \\times \\ell$)','III\n($R \\times \\ell$)'],fontsize=8)
ax.axhline(y=0.97,color='blue',ls='--',alpha=0.7,lw=0.8,label='Ferro (0,97)')
ax.axhline(y=1.43,color='green',ls='--',alpha=0.7,lw=0.8,label=u'A\u00e7o carbono (1,43)')
ax.set_ylabel('$\\rho$ ($\\times 10^{-7}\\;\\Omega\\cdot$m)')
ax.legend(fontsize=7,loc='upper right')
plt.tight_layout()
plt.savefig(f'{output_dir}/comparacao.png',bbox_inches='tight')
plt.close()

print("\nDone. Figuras em:", output_dir)
