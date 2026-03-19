"""
PWR vs APWR: Квадратная и Гексагональная Решётки
Полный физический анализ — Нейтроника Реактора
================================================
"""


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import RegularPolygon, Circle
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import j0
import warnings
warnings.filterwarnings('ignore')


plt.rcParams['font.family'] = 'DejaVu Sans'


# ─────────────────────────────────────────────
# ФИЗИЧЕСКИЕ КОНСТАНТЫ
# ─────────────────────────────────────────────
N_A = 6.02214076e23
b   = 1e-24


enrichment = 0.045
rho_UO2    = 10.4
M_U235, M_U238, M_O = 235.044, 238.051, 15.999
M_UO2 = enrichment*M_U235 + (1-enrichment)*M_U238 + 2*M_O


N_UO2  = rho_UO2 * N_A / M_UO2
N_U235 = enrichment * N_UO2
N_U238 = (1-enrichment) * N_UO2
N_O_f  = 2 * N_UO2
N_U    = N_U235 + N_U238


sigma_f_235, sigma_a_235, nu_235 = 582.6, 694.0, 2.432
sigma_a_238, sigma_f_238, nu_238 = 2.73, 0.0, 2.47
sigma_a_O = 2.7e-4


Sigma_f_fuel = (N_U235*sigma_f_235 + N_U238*sigma_f_238)*b
Sigma_a_fuel = (N_U235*sigma_a_235 + N_U238*sigma_a_238 + N_O_f*sigma_a_O)*b


rho_H2O = 0.70; M_H2O = 18.015
N_H2O = rho_H2O * N_A / M_H2O
sigma_a_H2O, sigma_s_H2O, xi_H2O = 0.664, 49.2, 0.920
Sigma_a_mod = N_H2O * sigma_a_H2O * b
Sigma_s_mod = N_H2O * sigma_s_H2O * b


# ─────────────────────────────────────────────
# ФУНКЦИИ
# ─────────────────────────────────────────────


def square_cell(P, r):
   A_cell = P**2; A_fuel = np.pi*r**2; A_mod = A_cell-A_fuel
   return dict(A_cell=A_cell, A_fuel=A_fuel, A_mod=A_mod, Vm_Vf=A_mod/A_fuel, eta_pack=A_fuel/A_cell)


def hex_cell(P, r):
   A_cell = (np.sqrt(3)/2)*P**2; A_fuel = np.pi*r**2; A_mod = A_cell-A_fuel
   return dict(A_cell=A_cell, A_fuel=A_fuel, A_mod=A_mod, Vm_Vf=A_mod/A_fuel, eta_pack=A_fuel/A_cell)


def I_eff_dresner(r_cm):
   SM = 2.0 / (rho_UO2 * r_cm)
   return 2.73 + 26.6 * np.sqrt(SM)


def four_factors(r_fuel_cm, Vm_Vf):
   eta = (nu_235*N_U235*sigma_f_235*b + nu_238*N_U238*sigma_f_238*b) / Sigma_a_fuel
   f   = 1.0 / (1.0 + (Sigma_a_mod/Sigma_a_fuel)*Vm_Vf)
   eps = 1.035
   I_eff = I_eff_dresner(r_fuel_cm)
   p = np.exp(-N_U * I_eff * b / (xi_H2O * Sigma_s_mod * Vm_Vf))
   return dict(eta=eta, f=f, eps=eps, p=p, k_inf=eta*eps*p*f)


def flux_radial(r_arr, R_core):
   phi = j0(2.4048 * r_arr / (R_core*1.05))
   return np.clip(phi, 0, None) / np.max(np.clip(phi, 0, None))


r_fuel_draw = 0.41; r_pin = 0.475
P_sq = 1.26; P_hex = 1.117
A_hex_cell = (np.sqrt(3)/2)*P_hex**2


VmVf_pwr_act  = square_cell(P_sq,  r_fuel_draw)['Vm_Vf']
VmVf_apwr_act = hex_cell(P_hex, r_fuel_draw)['Vm_Vf']
k_pwr_act     = four_factors(r_fuel_draw, VmVf_pwr_act)['k_inf']
k_apwr_act    = four_factors(r_fuel_draw, VmVf_apwr_act)['k_inf']


# ═══════════════════════════════════════════════════════════════
# ГРАФИК 1: ГЕОМЕТРИЯ ЕДИНИЧНЫХ ЯЧЕЕК
# ═══════════════════════════════════════════════════════════════


fig1, axes = plt.subplots(1, 2, figsize=(14, 7))
fig1.patch.set_facecolor('#0d1117')


ax = axes[0]; ax.set_facecolor('#0d1117')
for i in range(5):
   for j in range(5):
       cx, cy = i*P_sq, j*P_sq
       ax.add_patch(plt.Rectangle((cx-P_sq/2,cy-P_sq/2),P_sq,P_sq,
                                   facecolor='#1e3a5f',edgecolor='#4fc3f7',lw=1.5))
       ax.add_patch(Circle((cx,cy),r_fuel_draw,color='#ff6b35',zorder=5))
       ax.add_patch(Circle((cx,cy),r_pin,fill=False,edgecolor='#b0bec5',lw=1.5,zorder=4))


ax.add_patch(plt.Rectangle((-P_sq/2,-P_sq/2),P_sq,P_sq,fill=False,
                            edgecolor='#ffeb3b',lw=3,linestyle='--',zorder=10))
ax.annotate('',xy=(0,-0.4),xytext=(P_sq,-0.4),
           arrowprops=dict(arrowstyle='<->',color='white',lw=2))
ax.text(P_sq/2,-0.62,f'P = {P_sq*10:.1f} мм',ha='center',color='white',fontsize=11,fontweight='bold')


Ac=P_sq**2; Af=np.pi*r_fuel_draw**2
fmla = (r"$A_{\rm яч} = P^2 = "+f"{Ac:.4f}"+r"\ см^2$"+"\n"+
       r"$A_{\rm топл} = \pi r^2 = "+f"{Af:.4f}"+r"\ см^2$"+"\n"+
       r"$\eta_{\rm упак} = "+f"{Af/Ac:.3f}"+"$"+"\n"+
       r"$V_м/V_т = "+f"{(Ac-Af)/Af:.2f}"+"$")
ax.text(5.5,2.5,fmla,fontsize=10,color='#ffeb3b',
       bbox=dict(boxstyle='round,pad=0.5',facecolor='#1a237e',alpha=0.85),va='center')
ax.set_xlim(-0.8,7.2); ax.set_ylim(-0.9,5.5); ax.set_aspect('equal')
ax.set_title('PWR — КВАДРАТНАЯ РЕШЁТКА',color='#4fc3f7',fontsize=13,fontweight='bold',pad=12)
ax.tick_params(colors='gray')
for sp in ax.spines.values(): sp.set_edgecolor('#333')
ax.legend(handles=[mpatches.Patch(color='#ff6b35',label='Топливо UO₂'),
                  mpatches.Patch(color='#b0bec5',label='Оболочка Zircaloy'),
                  mpatches.Patch(color='#1e3a5f',label='Замедлитель H₂O'),
                  mpatches.Patch(color='#ffeb3b',label='Единичная ячейка')],
         loc='lower left',fontsize=8,facecolor='#1a237e',edgecolor='white',labelcolor='white')


ax2 = axes[1]; ax2.set_facecolor('#0d1117')
positions = []
for i in range(-2,3):
   for j in range(-2,3):
       x=i*P_hex+j*P_hex*0.5; y=j*P_hex*np.sqrt(3)/2
       if abs(x)<2.8 and abs(y)<2.5: positions.append((x,y))


for cx,cy in positions:
   ax2.add_patch(RegularPolygon((cx,cy),numVertices=6,radius=P_hex/np.sqrt(3),
                                 orientation=0,facecolor='#1b5e20',edgecolor='#69f0ae',lw=1.5))
   ax2.add_patch(Circle((cx,cy),r_fuel_draw*0.88,color='#ff6b35',zorder=5))
   ax2.add_patch(Circle((cx,cy),r_pin*0.88,fill=False,edgecolor='#b0bec5',lw=1.5,zorder=4))


ax2.add_patch(RegularPolygon((0,0),numVertices=6,radius=P_hex/np.sqrt(3),
                              orientation=0,facecolor='none',edgecolor='#ffeb3b',lw=3,linestyle='--',zorder=10))
ax2.annotate('',xy=(-P_hex/2,-2.8),xytext=(P_hex/2,-2.8),
            arrowprops=dict(arrowstyle='<->',color='white',lw=2))
ax2.text(0,-3.1,f'P = {P_hex*10:.2f} мм',ha='center',color='white',fontsize=11,fontweight='bold')


Ah=A_hex_cell; Afh=np.pi*r_fuel_draw**2
fmla2=(r"$A_{\rm яч}=\frac{\sqrt{3}}{2}P^2="+f"{Ah:.4f}"+r"\ см^2$"+"\n"+
      r"$A_{\rm топл}=\pi r^2="+f"{Afh:.4f}"+r"\ см^2$"+"\n"+
      r"$\eta_{\rm упак}="+f"{Afh/Ah:.3f}"+"$"+"\n"+
      r"$V_м/V_т="+f"{(Ah-Afh)/Afh:.2f}"+"$")
ax2.text(2.2,0,fmla2,fontsize=10,color='#69f0ae',
        bbox=dict(boxstyle='round,pad=0.5',facecolor='#1a3300',alpha=0.85),va='center')
ax2.set_xlim(-3.5,4.5); ax2.set_ylim(-3.4,2.8); ax2.set_aspect('equal')
ax2.set_title('APWR — ГЕКСАГОНАЛЬНАЯ РЕШЁТКА',color='#69f0ae',fontsize=13,fontweight='bold',pad=12)
ax2.tick_params(colors='gray')
for sp in ax2.spines.values(): sp.set_edgecolor('#333')
ax2.legend(handles=[mpatches.Patch(color='#ff6b35',label='Топливо UO₂'),
                   mpatches.Patch(color='#b0bec5',label='Оболочка Zircaloy'),
                   mpatches.Patch(color='#1b5e20',label='Замедлитель H₂O'),
                   mpatches.Patch(color='#ffeb3b',label='Единичная ячейка')],
          loc='lower left',fontsize=8,facecolor='#1a3300',edgecolor='white',labelcolor='white')


plt.suptitle('PWR vs APWR: Геометрия Единичных Ячеек\n'
            r'$A^{\rm кв}_{\rm яч}=P^2$ против $A^{\rm гекс}_{\rm яч}=\frac{\sqrt{3}}{2}P^2$',
            color='white',fontsize=15,fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/01_geometriya.png',dpi=150,bbox_inches='tight',facecolor='#0d1117')
plt.close(); print("График 1: геометрия сохранён")


# ═══════════════════════════════════════════════════════════════
# ГРАФИК 2: КОЭФФИЦИЕНТ УПАКОВКИ
# ═══════════════════════════════════════════════════════════════


fig2, axes2 = plt.subplots(1,2,figsize=(14,6))
fig2.patch.set_facecolor('#0d1117')


D_pin=2*r_fuel_draw; PD=np.linspace(1.01,2.5,400)
eta_sq=np.pi/(4*PD**2); eta_hex=np.pi/(2*np.sqrt(3)*PD**2)
PD_pwr=P_sq/D_pin; PD_apwr=P_hex/D_pin


ax=axes2[0]; ax.set_facecolor('#111827')
ax.plot(PD,eta_sq*100,'#4fc3f7',lw=2.5,label='Квадратная (PWR)')
ax.plot(PD,eta_hex*100,'#69f0ae',lw=2.5,label='Гексагональная (APWR)')
ax.axvline(PD_pwr,color='#4fc3f7',lw=1.5,ls='--',alpha=0.7)
ax.axvline(PD_apwr,color='#69f0ae',lw=1.5,ls='--',alpha=0.7)


ep=eta_sq[np.argmin(np.abs(PD-PD_pwr))]; ea=eta_hex[np.argmin(np.abs(PD-PD_apwr))]
ax.scatter([PD_pwr],[ep*100],color='#4fc3f7',s=100,zorder=10)
ax.scatter([PD_apwr],[ea*100],color='#69f0ae',s=100,zorder=10)
ax.annotate(f'PWR: P/D={PD_pwr:.2f}\nη={ep*100:.1f}%',xy=(PD_pwr,ep*100),
           xytext=(PD_pwr+0.1,28),color='#4fc3f7',fontsize=9,fontweight='bold',
           arrowprops=dict(arrowstyle='->',color='#4fc3f7'))
ax.annotate(f'APWR: P/D={PD_apwr:.2f}\nη={ea*100:.1f}%',xy=(PD_apwr,ea*100),
           xytext=(PD_apwr+0.15,44),color='#69f0ae',fontsize=9,fontweight='bold',
           arrowprops=dict(arrowstyle='->',color='#69f0ae'))
ax.axhline(np.pi/4*100,color='#4fc3f7',lw=1,ls=':',alpha=0.5)
ax.axhline(np.pi/(2*np.sqrt(3))*100,color='#69f0ae',lw=1,ls=':',alpha=0.5)
ax.text(2.3,np.pi/4*100+1,f'макс={np.pi/4*100:.1f}%',color='#4fc3f7',fontsize=8)
ax.text(2.3,np.pi/(2*np.sqrt(3))*100+1,f'макс={np.pi/(2*np.sqrt(3))*100:.1f}%',color='#69f0ae',fontsize=8)
ax.set_xlabel('Отношение P/D (Шаг / Диаметр)',color='white',fontsize=11)
ax.set_ylabel('Коэффициент упаковки η (%)',color='white',fontsize=11)
ax.set_title('Коэффициент Упаковки Топлива\n'
            r'$\eta_{\rm кв}=\frac{\pi}{4(P/D)^2}$  против  $\eta_{\rm гекс}=\frac{\pi}{2\sqrt{3}(P/D)^2}$',
            color='white',fontsize=12,fontweight='bold')
ax.tick_params(colors='white'); ax.grid(True,alpha=0.2,color='gray')
ax.legend(fontsize=10,facecolor='#1a237e',edgecolor='white',labelcolor='white')
for sp in ax.spines.values(): sp.set_edgecolor('#333')


ax3=axes2[1]; ax3.set_facecolor('#111827')
VmVf_sq_a=(PD**2-np.pi/4)/(np.pi/4)
VmVf_hex_a=((np.sqrt(3)/2)*PD**2-np.pi/4)/(np.pi/4)
ax3.plot(PD,VmVf_sq_a,'#4fc3f7',lw=2.5,label='Квадратная (PWR)')
ax3.plot(PD,VmVf_hex_a,'#69f0ae',lw=2.5,label='Гексагональная (APWR)')
ax3.axvline(PD_pwr,color='#4fc3f7',lw=1.5,ls='--',alpha=0.7)
ax3.axvline(PD_apwr,color='#69f0ae',lw=1.5,ls='--',alpha=0.7)
ax3.scatter([PD_pwr],[VmVf_pwr_act],color='#4fc3f7',s=100,zorder=10)
ax3.scatter([PD_apwr],[VmVf_apwr_act],color='#69f0ae',s=100,zorder=10)
ax3.annotate(f'PWR:\nVм/Vт={VmVf_pwr_act:.2f}',xy=(PD_pwr,VmVf_pwr_act),
            xytext=(PD_pwr+0.1,VmVf_pwr_act+0.3),color='#4fc3f7',fontsize=9,
            arrowprops=dict(arrowstyle='->',color='#4fc3f7'))
ax3.annotate(f'APWR:\nVм/Vт={VmVf_apwr_act:.2f}',xy=(PD_apwr,VmVf_apwr_act),
            xytext=(PD_apwr+0.12,VmVf_apwr_act+0.4),color='#69f0ae',fontsize=9,
            arrowprops=dict(arrowstyle='->',color='#69f0ae'))
ax3.set_xlabel('Отношение P/D',color='white',fontsize=11)
ax3.set_ylabel('Отношение Vм/Vт',color='white',fontsize=11)
ax3.set_title('Отношение Vм/Vт: Индикатор Замедления\n'
             r'$\frac{V_м}{V_т}^{\rm кв}=\frac{P^2-\pi r^2}{\pi r^2}$  против  '
             r'$\frac{V_м}{V_т}^{\rm гекс}=\frac{\frac{\sqrt{3}}{2}P^2-\pi r^2}{\pi r^2}$',
             color='white',fontsize=12,fontweight='bold')
ax3.tick_params(colors='white'); ax3.grid(True,alpha=0.2,color='gray')
ax3.legend(fontsize=10,facecolor='#1a3300',edgecolor='white',labelcolor='white')
for sp in ax3.spines.values(): sp.set_edgecolor('#333')


plt.suptitle('Коэффициент Упаковки и Vм/Vт — Сравнение\nГексагональная решётка вмещает больше топлива',
            color='white',fontsize=14,fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/02_upakovka.png',dpi=150,bbox_inches='tight',facecolor='#0d1117')
plt.close(); print("График 2: коэффициент упаковки сохранён")


# ═══════════════════════════════════════════════════════════════
# ГРАФИК 3: ЧЕТЫРЁХФАКТОРНАЯ ФОРМУЛА
# ═══════════════════════════════════════════════════════════════


fig3,axes3=plt.subplots(2,2,figsize=(15,11))
fig3.patch.set_facecolor('#0d1117')
vmvf=np.linspace(0.5,6.0,500)


k_pwr_arr  = np.array([four_factors(r_fuel_draw,v)['k_inf'] for v in vmvf])
k_apwr_arr = np.array([four_factors(r_fuel_draw,v)['k_inf'] for v in vmvf])
f_pwr_arr  = np.array([four_factors(r_fuel_draw,v)['f']     for v in vmvf])
p_pwr_arr  = np.array([four_factors(r_fuel_draw,v)['p']     for v in vmvf])


# k∞
ax=axes3[0,0]; ax.set_facecolor('#111827')
ax.plot(vmvf,k_pwr_arr,'#4fc3f7',lw=3,label='PWR (квадратная)')
ax.plot(vmvf,k_apwr_arr,'#69f0ae',lw=3,ls='--',label='APWR (гексагональная)')
ax.axhline(1.0,color='white',lw=1,ls=':',alpha=0.5)
ax.scatter([VmVf_pwr_act],[k_pwr_act],s=150,color='#4fc3f7',zorder=10,marker='*')
ax.scatter([VmVf_apwr_act],[k_apwr_act],s=150,color='#69f0ae',zorder=10,marker='*')
ax.annotate(f'PWR\nk∞={k_pwr_act:.4f}',xy=(VmVf_pwr_act,k_pwr_act),
           xytext=(VmVf_pwr_act+0.3,k_pwr_act-0.05),color='#4fc3f7',fontsize=9,fontweight='bold',
           arrowprops=dict(arrowstyle='->',color='#4fc3f7',lw=1.5))
ax.annotate(f'APWR\nk∞={k_apwr_act:.4f}',xy=(VmVf_apwr_act,k_apwr_act),
           xytext=(VmVf_apwr_act+0.35,k_apwr_act+0.02),color='#69f0ae',fontsize=9,fontweight='bold',
           arrowprops=dict(arrowstyle='->',color='#69f0ae',lw=1.5))
idx_opt=np.argmax(k_pwr_arr)
ax.scatter([vmvf[idx_opt]],[k_pwr_arr[idx_opt]],s=200,color='#ff5722',marker='D',zorder=11)
ax.text(vmvf[idx_opt]+0.1,k_pwr_arr[idx_opt]+0.005,
       f'Оптимум\nVм/Vт={vmvf[idx_opt]:.2f}',color='#ff5722',fontsize=8)
ax.set_xlabel('Vм/Vт',color='white'); ax.set_ylabel('k∞',color='white')
ax.set_title(r'$k_\infty=\eta\cdot\varepsilon\cdot p\cdot f$ против $V_м/V_т$',color='white',fontsize=12,fontweight='bold')
ax.tick_params(colors='white'); ax.grid(True,alpha=0.15,color='gray')
ax.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax.spines.values(): sp.set_edgecolor('#444')


# f
ax2=axes3[0,1]; ax2.set_facecolor('#111827')
ax2.plot(vmvf,f_pwr_arr,'#4fc3f7',lw=2.5,label='PWR')
ax2.plot(vmvf,f_pwr_arr,'#69f0ae',lw=2.5,ls='--',label='APWR')
fv_p=four_factors(r_fuel_draw,VmVf_pwr_act)['f']
fv_a=four_factors(r_fuel_draw,VmVf_apwr_act)['f']
ax2.scatter([VmVf_pwr_act],[fv_p],s=120,color='#4fc3f7',marker='*',zorder=10)
ax2.scatter([VmVf_apwr_act],[fv_a],s=120,color='#69f0ae',marker='*',zorder=10)
ax2.annotate(f'f={fv_p:.3f}',xy=(VmVf_pwr_act,fv_p),xytext=(VmVf_pwr_act+0.4,fv_p+0.03),color='#4fc3f7',fontsize=9)
ax2.annotate(f'f={fv_a:.3f}',xy=(VmVf_apwr_act,fv_a),xytext=(VmVf_apwr_act+0.4,fv_a-0.04),color='#69f0ae',fontsize=9)
ax2.set_xlabel('Vм/Vт',color='white')
ax2.set_ylabel('f – коэфф. использования тепловых нейтронов',color='white')
ax2.set_title(r'$f=\frac{\Sigma_{a,т}V_т}{\Sigma_{a,т}V_т+\Sigma_{a,з}V_м}=\frac{1}{1+\frac{\Sigma_{a,з}}{\Sigma_{a,т}}\cdot\frac{V_м}{V_т}}$',
             color='white',fontsize=11)
ax2.tick_params(colors='white'); ax2.grid(True,alpha=0.15)
ax2.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax2.spines.values(): sp.set_edgecolor('#444')


# p
ax3_=axes3[1,0]; ax3_.set_facecolor('#111827')
ax3_.plot(vmvf,p_pwr_arr,'#4fc3f7',lw=2.5,label='PWR')
ax3_.plot(vmvf,p_pwr_arr,'#69f0ae',lw=2.5,ls='--',label='APWR')
pv_p=four_factors(r_fuel_draw,VmVf_pwr_act)['p']
pv_a=four_factors(r_fuel_draw,VmVf_apwr_act)['p']
ax3_.scatter([VmVf_pwr_act],[pv_p],s=120,color='#4fc3f7',marker='*',zorder=10)
ax3_.scatter([VmVf_apwr_act],[pv_a],s=120,color='#69f0ae',marker='*',zorder=10)
ax3_.annotate(f'p={pv_p:.4f}',xy=(VmVf_pwr_act,pv_p),xytext=(VmVf_pwr_act+0.3,pv_p-0.06),color='#4fc3f7',fontsize=9)
ax3_.annotate(f'p={pv_a:.4f}',xy=(VmVf_apwr_act,pv_a),xytext=(VmVf_apwr_act+0.3,pv_a+0.04),color='#69f0ae',fontsize=9)
ax3_.set_xlabel('Vм/Vт',color='white')
ax3_.set_ylabel('p – вероятность избежать резонансного захвата',color='white')
ax3_.set_title(r'$p=\exp\!\left[-\frac{N_U\cdot I_{\rm эфф}}{\xi\cdot\Sigma_{s,з}\cdot(V_м/V_т)}\right]$'
              '\n(Дрезнер: '+r'$I_{\rm эфф}=2{,}73+26{,}6\sqrt{S/M}$ барн)',color='white',fontsize=11)
ax3_.tick_params(colors='white'); ax3_.grid(True,alpha=0.15)
ax3_.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax3_.spines.values(): sp.set_edgecolor('#444')


# Столбчатая диаграмма факторов
ax4=axes3[1,1]; ax4.set_facecolor('#111827')
fp=four_factors(r_fuel_draw,VmVf_pwr_act)
fa=four_factors(r_fuel_draw,VmVf_apwr_act)
labels=['η (воспроизв.)','ε (быстрые)','p (резонанс)','f (использ.)','k∞']
vp=[fp['eta'],fp['eps'],fp['p'],fp['f'],fp['k_inf']]
va=[fa['eta'],fa['eps'],fa['p'],fa['f'],fa['k_inf']]
x=np.arange(len(labels))
b1=ax4.bar(x-0.2,vp,0.38,label='PWR',color='#4fc3f7',alpha=0.85,edgecolor='white')
b2=ax4.bar(x+0.2,va,0.38,label='APWR',color='#69f0ae',alpha=0.85,edgecolor='white')
for bar,val in zip(b1,vp):
   ax4.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.005,f'{val:.4f}',
            ha='center',va='bottom',color='#4fc3f7',fontsize=8,rotation=45)
for bar,val in zip(b2,va):
   ax4.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.005,f'{val:.4f}',
            ha='center',va='bottom',color='#69f0ae',fontsize=8,rotation=45)
ax4.set_xticks(x); ax4.set_xticklabels(labels,color='white',rotation=20,ha='right',fontsize=9)
ax4.set_ylabel('Значение фактора',color='white')
ax4.set_title('Сравнение Четырёх Факторов\n(в реальных рабочих точках)',color='white',fontsize=12)
ax4.tick_params(colors='white'); ax4.grid(True,alpha=0.15,axis='y')
ax4.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax4.spines.values(): sp.set_edgecolor('#444')


plt.suptitle(r'$k_\infty=\eta\cdot\varepsilon\cdot p\cdot f$ — Анализ Четырёхфакторной Формулы'
            '\nPWR (квадратная) против APWR (гексагональная)',
            color='white',fontsize=15,fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/03_chetyre_faktora.png',dpi=150,bbox_inches='tight',facecolor='#0d1117')
plt.close(); print("График 3: четырёхфакторная формула сохранён")


# ═══════════════════════════════════════════════════════════════
# ГРАФИК 4: НЕЙТРОННЫЙ ПОТОК
# ═══════════════════════════════════════════════════════════════


fig4,axes4=plt.subplots(1,2,figsize=(15,7))
fig4.patch.set_facecolor('#0d1117')


R_pwr_cm=200.0; R_apwr_cm=145.0
r_pwr_r=np.linspace(0,R_pwr_cm,600); r_apwr_r=np.linspace(0,R_apwr_cm,600)
phi_pwr=flux_radial(r_pwr_r,R_pwr_cm); phi_apwr=flux_radial(r_apwr_r,R_apwr_cm)


ax=axes4[0]; ax.set_facecolor('#111827')
ax.plot(r_pwr_r/R_pwr_cm*100,phi_pwr,'#4fc3f7',lw=2.5,label='PWR (R≈200 см)')
ax.plot(r_apwr_r/R_apwr_cm*100,phi_apwr,'#69f0ae',lw=2.5,ls='--',label='APWR (R≈145 см)')
ax.fill_between(r_pwr_r/R_pwr_cm*100,0,phi_pwr,alpha=0.12,color='#4fc3f7')
ax.fill_between(r_apwr_r/R_apwr_cm*100,0,phi_apwr,alpha=0.12,color='#69f0ae')
ax.set_xlabel('Нормализованный радиус r/R (%)',color='white',fontsize=11)
ax.set_ylabel('Нормализованный поток φ(r)/φ₀',color='white',fontsize=11)
ax.set_title('Радиальное Распределение Нейтронного Потока\n'
            r'$\phi(r)=\phi_0\cdot J_0\!\left(2{,}4048\,\frac{r}{\tilde{R}}\right)$',
            color='white',fontsize=12,fontweight='bold')
ax.tick_params(colors='white'); ax.grid(True,alpha=0.15)
ax.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax.spines.values(): sp.set_edgecolor('#444')
ax.set_xlim(0,100); ax.set_ylim(0,1.05)


ax2=axes4[1]; ax2.set_facecolor('#111827')
x2d=np.linspace(-1,1,300); y2d=np.linspace(-1,1,300)
X,Y=np.meshgrid(x2d,y2d); Rn=np.sqrt(X**2+Y**2)
PHI2D=np.where(Rn<=1,j0(2.4048*np.clip(Rn,0,0.99)),0)
PHI2D=np.clip(PHI2D,0,None)
cmap_r=LinearSegmentedColormap.from_list('reactor',
   ['#000033','#003366','#006699','#00aacc','#00ff99','#ffff00','#ff6600','#cc0000'])
im=ax2.contourf(X,Y,PHI2D,levels=60,cmap=cmap_r)
plt.colorbar(im,ax=ax2,label='φ/φ₀',format='%.2f')
theta_c=np.linspace(0,2*np.pi,200)
ax2.plot(np.cos(theta_c),np.sin(theta_c),'white',lw=2,label='Граница а/з')
ax2.plot([0],[0],'w*',markersize=12,label='Центр а/з')
ax2.set_xlabel('x/R',color='white'); ax2.set_ylabel('y/R',color='white')
ax2.set_title('2D Карта Потока (Цилиндрическая А/З)\n'
             r'APWR: $J_0(2{,}4048\cdot r/\tilde{R})$ — распределение',
             color='white',fontsize=12,fontweight='bold')
ax2.tick_params(colors='white'); ax2.set_aspect('equal')
ax2.legend(fontsize=9,facecolor='#1a237e',labelcolor='white',loc='upper right')
for sp in ax2.spines.values(): sp.set_edgecolor('#444')


plt.suptitle('Распределение Нейтронного Потока — Диффузионная Теория\n'
            'Решение с функцией Бесселя: одногрупповое диффузионное уравнение',
            color='white',fontsize=14,fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/04_potok.png',dpi=150,bbox_inches='tight',facecolor='#0d1117')
plt.close(); print("График 4: нейтронный поток сохранён")


# ═══════════════════════════════════════════════════════════════
# ГРАФИК 5: СБОРКИ И МОЩНОСТЬ
# ═══════════════════════════════════════════════════════════════


fig5,axes5=plt.subplots(1,3,figsize=(16,6))
fig5.patch.set_facecolor('#0d1117')


ax=axes5[0]; ax.set_facecolor('#111827')
n_p=17; Pmm=12.6; rpm=4.75
for i in range(n_p):
   for j in range(n_p):
       x=(i-n_p//2)*Pmm; y=(j-n_p//2)*Pmm
       is_c=(i in [2,5,8,11,14] and j in [2,5,8,11,14])
       ax.add_patch(Circle((x,y),rpm*0.55,color='#aaaaaa' if is_c else '#ff6b35',zorder=3))
sq_s=n_p*Pmm
ax.add_patch(plt.Rectangle((-sq_s/2,-sq_s/2),sq_s,sq_s,fill=False,edgecolor='#4fc3f7',lw=2.5))
ax.set_xlim(-sq_s*0.6,sq_s*0.6); ax.set_ylim(-sq_s*0.6,sq_s*0.6); ax.set_aspect('equal')
ax.set_title(f'PWR Сборка (17×17)\n{n_p**2} стержней, P={Pmm}мм',color='#4fc3f7',fontsize=11,fontweight='bold')
ax.tick_params(colors='white')
ax.text(0,-sq_s*0.52,f'Размер: {sq_s:.0f}×{sq_s:.0f} мм²',ha='center',color='white',fontsize=9)
ax.legend(handles=[mpatches.Patch(color='#ff6b35',label='Топливо UO₂'),
                  mpatches.Patch(color='#aaaaaa',label='Упр. стержень')],
         fontsize=8,facecolor='#1a237e',labelcolor='white',loc='upper right')
for sp in ax.spines.values(): sp.set_edgecolor('#444')


ax2=axes5[1]; ax2.set_facecolor('#111827')
Ph_mm=11.17
for q in range(-9,10):
   for s in range(-9,10):
       rc=-q-s
       if abs(q)<=9 and abs(s)<=9 and abs(rc)<=9:
           x=Ph_mm*(q+s*0.5); y=Ph_mm*s*np.sqrt(3)/2
           if abs(x)<95 and abs(y)<95:
               ax2.add_patch(Circle((x,y),Ph_mm*0.4,color='#ff6b35',zorder=3))
he=Ph_mm*9
for angle in range(6):
   a1=np.radians(angle*60); a2=np.radians((angle+1)*60)
   ax2.plot([he*np.cos(a1),he*np.cos(a2)],[he*np.sin(a1),he*np.sin(a2)],'#69f0ae',lw=2.5)
ax2.set_xlim(-he*1.15,he*1.15); ax2.set_ylim(-he*1.15,he*1.15); ax2.set_aspect('equal')
ax2.set_title(f'APWR Сборка (гексагональная)\nP={Ph_mm}мм',color='#69f0ae',fontsize=11,fontweight='bold')
ax2.tick_params(colors='white')
ax2.text(0,-he*1.05,f'Под ключ ≈ {2*he:.0f} мм',ha='center',color='white',fontsize=9)
for sp in ax2.spines.values(): sp.set_edgecolor('#444')


ax3=axes5[2]; ax3.set_facecolor('#111827')
pwr_th=3411; apwr_th=4466
pwr_v=np.pi*2.1**2*4.8; apwr_v=np.pi*1.45**2*3.66
pwr_pd2=pwr_th/pwr_v; apwr_pd2=apwr_th/apwr_v
cats=['Тепловая\nмощность (МВт)','Объём а/з\n(м³)','Уд. мощность\n(МВт/м³)']
vp2=[pwr_th,pwr_v,pwr_pd2]; va2=[apwr_th,apwr_v,apwr_pd2]
xp=np.arange(len(cats))
b1=ax3.bar(xp-0.22,vp2,0.42,label='PWR',color='#4fc3f7',alpha=0.85,edgecolor='white')
b2=ax3.bar(xp+0.22,va2,0.42,label='APWR',color='#69f0ae',alpha=0.85,edgecolor='white')
for bar,v in zip(b1,vp2):
   ax3.text(bar.get_x()+bar.get_width()/2,bar.get_height()*1.01,f'{v:.0f}',
            ha='center',va='bottom',color='#4fc3f7',fontsize=9,fontweight='bold')
for bar,v in zip(b2,va2):
   ax3.text(bar.get_x()+bar.get_width()/2,bar.get_height()*1.01,f'{v:.0f}',
            ha='center',va='bottom',color='#69f0ae',fontsize=9,fontweight='bold')
ax3.set_xticks(xp); ax3.set_xticklabels(cats,color='white',fontsize=9)
ax3.set_title('Сравнение Параметров Мощности\n(APWR: компактнее, мощнее)',
             color='white',fontsize=11,fontweight='bold')
ax3.tick_params(colors='white'); ax3.grid(True,alpha=0.15,axis='y')
ax3.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax3.spines.values(): sp.set_edgecolor('#444')


plt.suptitle('APWR: Высокая Плотность Топлива и Компактная Активная Зона\nГексагональная решётка — больше стержней в одной сборке',
            color='white',fontsize=14,fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/05_sborka.png',dpi=150,bbox_inches='tight',facecolor='#0d1117')
plt.close(); print("График 5: сборки сохранён")


# ═══════════════════════════════════════════════════════════════
# ГРАФИК 6: ИТОГОВЫЙ ДАШБОРД
# ═══════════════════════════════════════════════════════════════


fig6=plt.figure(figsize=(18,12))
fig6.patch.set_facecolor('#0a0a0f')
gs=gridspec.GridSpec(3,4,figure=fig6,hspace=0.45,wspace=0.4)


ax_m=fig6.add_subplot(gs[0,:2]); ax_m.set_facecolor('#111827')
params=['P (мм)','r_топл (мм)','Vм/Vт','η_упак (%)','k∞','I_эфф (барн)']
vp3=[12.6,4.1,round(VmVf_pwr_act,3),round(square_cell(P_sq,r_fuel_draw)['eta_pack']*100,2),
    round(k_pwr_act,4),round(I_eff_dresner(r_fuel_draw),2)]
va3=[11.17,4.1,round(VmVf_apwr_act,3),round(hex_cell(P_hex,r_fuel_draw)['eta_pack']*100,2),
    round(k_apwr_act,4),round(I_eff_dresner(r_fuel_draw),2)]
xm=np.arange(len(params))
ax_m.bar(xm-0.2,[v/max(p,a) for v,p,a in zip(vp3,vp3,va3)],0.38,label='PWR',color='#4fc3f7',alpha=0.8)
ax_m.bar(xm+0.2,[v/max(p,a) for v,p,a in zip(va3,vp3,va3)],0.38,label='APWR',color='#69f0ae',alpha=0.8)
ax_m.set_xticks(xm); ax_m.set_xticklabels(params,color='white',fontsize=9)
ax_m.set_ylabel('Нормализованное значение',color='white',fontsize=9)
ax_m.set_title('Сравнение Основных Параметров (нормализованные)',color='white',fontsize=11)
ax_m.tick_params(colors='white'); ax_m.grid(True,alpha=0.15,axis='y')
ax_m.legend(fontsize=9,facecolor='#1a237e',labelcolor='white')
for sp in ax_m.spines.values(): sp.set_edgecolor('#444')


ax_t=fig6.add_subplot(gs[0,2:]); ax_t.set_facecolor('#0a0a0f'); ax_t.axis('off')
Ah2=hex_cell(P_hex,r_fuel_draw)['A_cell']; As2=square_cell(P_sq,r_fuel_draw)['A_cell']
td=[['Параметр','PWR','APWR','Разница'],
   ['Тип решётки','Квадратная','Гексагон.','–'],
   ['Шаг P (мм)','12.6','11.17','−11.4%'],
   ['Радиус топлива (мм)','4.1','4.1','0%'],
   ['Площадь ячейки (см²)',f'{As2:.4f}',f'{Ah2:.4f}',f'{(Ah2/As2-1)*100:.1f}%'],
   ['Vм/Vт',f'{VmVf_pwr_act:.3f}',f'{VmVf_apwr_act:.3f}',
    f'{(VmVf_apwr_act/VmVf_pwr_act-1)*100:.1f}%'],
   ['η_упак (%)',f'{square_cell(P_sq,r_fuel_draw)["eta_pack"]*100:.2f}',
    f'{hex_cell(P_hex,r_fuel_draw)["eta_pack"]*100:.2f}',
    f'+{(hex_cell(P_hex,r_fuel_draw)["eta_pack"]/square_cell(P_sq,r_fuel_draw)["eta_pack"]-1)*100:.1f}%'],
   ['k∞',f'{k_pwr_act:.4f}',f'{k_apwr_act:.4f}',f'{(k_apwr_act/k_pwr_act-1)*100:+.2f}%'],
   ['I_эфф (барн)',f'{I_eff_dresner(r_fuel_draw):.2f}',f'{I_eff_dresner(r_fuel_draw):.2f}','равны'],
   ['Тепл. мощность (МВт)','3411','4466','+30.9%'],
   ['Объём а/з (м³)',f'{pwr_v:.1f}',f'{apwr_v:.1f}',f'{(apwr_v/pwr_v-1)*100:.1f}%']]
ct=[]
for i in range(len(td)):
   if i==0: ct.append(['#1a3a5c']*4)
   elif i%2==0: ct.append(['#111827']*4)
   else: ct.append(['#0d1b2a']*4)
t=ax_t.table(cellText=td,cellLoc='center',loc='center',cellColours=ct)
t.auto_set_font_size(False); t.set_fontsize(8.5)
for (ri,ci),cell in t.get_celld().items():
   cell.set_edgecolor('#333')
   if ri==0: cell.set_text_props(color='#ffeb3b',fontweight='bold')
   elif ci==0: cell.set_text_props(color='#b0bec5')
   elif ci==1: cell.set_text_props(color='#4fc3f7')
   elif ci==2: cell.set_text_props(color='#69f0ae')
   else: cell.set_text_props(color='#ff8a65')
ax_t.set_title('Сводная Таблица Числовых Данных',color='white',fontsize=11,fontweight='bold')


ax_k=fig6.add_subplot(gs[1:,:2]); ax_k.set_facecolor('#111827')
ax_k.plot(vmvf,k_pwr_arr,'#4fc3f7',lw=3,label='PWR (квадратная)')
ax_k.plot(vmvf,k_apwr_arr,'#69f0ae',lw=3,ls='--',label='APWR (гексагональная)')
ax_k.axhline(1.0,color='#ff5722',lw=1.5,ls=':',label='k∞=1 (критический предел)')
ax_k.fill_between(vmvf,1.0,k_pwr_arr,where=k_pwr_arr>1,alpha=0.1,color='#4fc3f7')
ax_k.fill_between(vmvf,1.0,k_apwr_arr,where=k_apwr_arr>1,alpha=0.1,color='#69f0ae')
ax_k.scatter([VmVf_pwr_act,VmVf_apwr_act],[k_pwr_act,k_apwr_act],
            s=200,color=['#4fc3f7','#69f0ae'],zorder=10,marker='*')
ax_k.set_xlabel('Vм/Vт',color='white',fontsize=12)
ax_k.set_ylabel('k∞',color='white',fontsize=12)
ax_k.set_title(r'$k_\infty$ в Рабочих Точках: PWR против APWR',color='white',fontsize=12)
ax_k.tick_params(colors='white'); ax_k.grid(True,alpha=0.15)
ax_k.legend(fontsize=10,facecolor='#1a237e',labelcolor='white')
for sp in ax_k.spines.values(): sp.set_edgecolor('#444')


ax_adv=fig6.add_subplot(gs[1:,2:]); ax_adv.set_facecolor('#0a0a0f'); ax_adv.axis('off')
adv_txt="""
╔══════════════════════════════════════════╗
║   ФИЗИЧЕСКИЕ ПРЕИМУЩЕСТВА                ║
║   ГЕКСАГОНАЛЬНОЙ РЕШЁТКИ                 ║
╠══════════════════════════════════════════╣
║                                          ║
║  1. ГЕОМЕТРИЧЕСКОЕ ПРЕИМУЩЕСТВО:         ║
║     η_max(гекс) = π/(2√3) ≈ 90.7%        ║
║     η_max(кв)   = π/4     ≈ 78.5%        ║
║     → +15% больше топлива вмещается      ║
║                                          ║
║  2. СИММЕТРИЯ РЕШЁТКИ:                   ║
║     6 ближайших соседей у каждого        ║
║     стержня (в квадратной — только 4)    ║
║     → Равномерное энерговыделение        ║
║                                          ║
║  3. КОМПАКТНАЯ АКТИВНАЯ ЗОНА:            ║
║     При той же мощности — меньший        ║
║     объём → экономия материалов          ║
║                                          ║
║  4. НЕЙТРОННАЯ ЭКОНОМИЯ:                 ║
║     Оптимизация k∞ через Vм/Vт;          ║
║     более высокая плотность топлива      ║
║                                          ║
║  5. ТЕПЛОСЪЁМ:                           ║
║     6 соседних стержней → лучшее         ║
║     перераспределение теплового потока   ║
║                                          ║
║  КЛЮЧЕВОЕ СООТНОШЕНИЕ:                   ║
║  A_гекс/A_кв = √3/2 ≈ 0.866              ║
║  → на 13.4% меньше площадь ячейки        ║
╚══════════════════════════════════════════╝
"""
ax_adv.text(0.05,0.95,adv_txt,transform=ax_adv.transAxes,fontsize=9.5,
           color='#69f0ae',va='top',fontfamily='monospace',
           bbox=dict(boxstyle='round',facecolor='#0d2b1a',edgecolor='#69f0ae',alpha=0.9))


plt.suptitle('PWR против APWR — Полный Физический Анализ\n'
            'Квадратная vs Гексагональная Решётка: Почему Гексагональная Эффективнее?',
            color='white',fontsize=16,fontweight='bold',y=1.01)
plt.savefig('/mnt/user-data/outputs/06_itogovyi.png',dpi=150,bbox_inches='tight',facecolor='#0a0a0f')
plt.close(); print("График 6: итоговый дашборд сохранён")


print("\n"+"="*60)
print("ВСЕ ГРАФИКИ УСПЕШНО СОХРАНЕНЫ!")
print("="*60)
print(f"\nPWR  : Vм/Vт={VmVf_pwr_act:.3f},  k∞={k_pwr_act:.4f},  η_упак={square_cell(P_sq,r_fuel_draw)['eta_pack']*100:.2f}%")
print(f"APWR : Vм/Vт={VmVf_apwr_act:.3f},  k∞={k_apwr_act:.4f},  η_упак={hex_cell(P_hex,r_fuel_draw)['eta_pack']*100:.2f}%")
print(f"η (коэфф. воспроизводства) = {four_factors(r_fuel_draw,2.0)['eta']:.4f}")
print(f"I_эфф (r={r_fuel_draw} см) = {I_eff_dresner(r_fuel_draw):.3f} барн")
print(f"Плотность мощности PWR:  {pwr_pd2:.1f} МВт/м³")
print(f"Плотность мощности APWR: {apwr_pd2:.1f} МВт/м³")
