# Importación de librerias
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Configuración principal
st.set_page_config(
    page_title= "Dinamica Estructural",
    layout= "wide",
    #initial_sidebar_state= "expanded"
)

# Títulos
st.title("Dinámica Estructural")

st.sidebar.title("Parámetros")
metodo_elegido = st.sidebar.radio("Método de cálculo", ["Analítico", "Beta de Newmark"], horizontal= False)
st.sidebar.write("---")
st.write(f"Método de cálculo: {metodo_elegido}")
st.write("---")

# Valores de entrada
m = st.sidebar.number_input("Masa $[Kgf*s^2/cm]$", min_value= 0.01, value= 1.0)                       # Masa [Kgf*s2/cm]
x_inicial = st.sidebar.number_input("Desplazamiento Inicial $[cm]$", value= 1)                                # Desplazamiento inicial [cm]
vel_inicial = st.sidebar.number_input("Velocidad Inicial $[cm/s]$")                                 # Velocidad inicial [cm/s]
k = st.sidebar.number_input("Rigidez del sistema $[Kgf/cm]$", value= 10)                                       # Rigidez lateral [Kgf/cm]
damp_ratio = st.sidebar.number_input("Fracción de amortiguamiento crítico", min_value= 0.0, step= 0.01)           # Fracción de amortiguamiento crítico, 5% para hormigón
t_max = st.sidebar.slider("Tiempo máximo para el gráfico [s]", min_value= 1, max_value= 20, value= 10)

# -----------------------------------------------------------------------------------------------------------------------------------------------------
# FUNCIONES para calcular valores
# Función para cálculo de x, v y a con el Método Analítico
def m_analitico(m, x_inicial, vel_inicial, k, damp_ratio, t_max):
    c_crit = 2*np.sqrt(m*k)                 # Amortiguamiento crítico [Kg*s/cm]
    c = damp_ratio * c_crit                 # Amortiguamiento real [Kg*s/cm]
    w = np.sqrt(k/m)                        # Frecuencia circular natural del sistema
    w_d = w*np.sqrt(1-damp_ratio**2)        # Frecuencia circular amortiguada
    f_d = w_d/(2*np.pi)                     # **Frecuencia Natural del sistema
    T_d = 1/f_d                             # **Periodo Natural de Vibración del sistema
    A = np.sqrt(((vel_inicial+damp_ratio*w*x_inicial)**2 + (x_inicial*w_d)**2) / w_d**2)                                    # Amplitud Máxima del sistema
    
    try:
        fi = np.arctan((x_inicial*w_d) / (vel_inicial+damp_ratio*w*x_inicial))                                                  # Angulo inicial
    except ZeroDivisionError:
        fi = 0

    # Respuestas del sistema
    t = np.arange(0, t_max, 0.01)                                                                                               # Vector con los valores del tiempo t
    x_t = A*np.exp(-damp_ratio*w*t) * np.sin(fi+w_d*t)                                                                      # Vector con los desplazamientos x
    vel_t = -A*w*damp_ratio*np.exp(-damp_ratio*w*t)*np.sin(fi+w_d*t) + A*w_d*np.exp(-damp_ratio*w*t)*np.cos(fi+w_d*t)                                                                                     # Vector con las velocidades
    acel_t = A*((w*damp_ratio)**2)*np.exp(-damp_ratio*w*t)*np.sin(fi+w_d*t) - 2*A*w*w_d*damp_ratio*np.exp(-damp_ratio*w*t)*np.cos(fi+w_d*t) - A*(w_d**2)*np.exp(-damp_ratio*w*t)*np.sin(fi+w_d*t)         # Vector con las aceleraciones

    return t, x_t, vel_t, acel_t, c_crit, w, w_d, f_d, T_d, A, fi

# Función para cálculo de x, v y a con el Método Beta de Newmark
def m_betanewmark(m, x_inicial, vel_inicial, k, damp_ratio, t_max):
    acel_inicial = 0
    
    delta_t = 0.01
    alpha = 0.25
    beta = 0.5

    a_0 = 1/(alpha*delta_t**2)
    a_1 = beta/(alpha*delta_t)
    a_2 = 1/(alpha*delta_t)
    a_3 = (1/(2*alpha)) - 1
    a_4 = (beta/alpha) - 1
    a_5 = (delta_t/2)*((beta/alpha)-2)
    a_6 = delta_t*(1-beta)
    a_7 = beta*delta_t

    c_crit = 2*np.sqrt(m*k)                 # Amortiguamiento crítico [Kg*s/cm]
    c = damp_ratio * c_crit                 # Amortiguamiento real [Kg*s/cm]

    k_efectiva = k + a_0*m + a_1*c

    # Respuestas del sistema
    t = np.arange(0, t_max, delta_t)                                                        # Vector con los valores del tiempo t
    x_t_B = np.array([x_inicial])                                                         # Vector con los desplazamientos x
    vel_t_B = np.array([vel_inicial])                                                     # Vector con las velocidades
    acel_t_B = np.array([acel_inicial])                                                   # Vector con las aceleraciones
    f_externa = np.zeros(len(t))                                                        # Vector con los valores de la fuerza externa, puede ser cero

    for i in range(1, len(t)):
        F = f_externa[i] + m*(a_0*x_t_B[i-1] + a_2*vel_t_B[i-1] + a_3*acel_t_B[i-1]) + c*(a_1*x_t_B[i-1]+a_4*vel_t_B[i-1]+a_5*acel_t_B[i-1])
        x_t_B = np.append(x_t_B, F/k_efectiva)
        acel_t_B = np.append(acel_t_B, a_0*(x_t_B[i]-x_t_B[i-1]) - a_2*vel_t_B[i-1] - a_3*acel_t_B[i-1])
        vel_t_B = np.append(vel_t_B, vel_t_B[i-1] + a_6*acel_t_B[i-1] + a_7*acel_t_B[i])

    return t, x_t_B, vel_t_B, acel_t_B, a_0, a_1, a_2, a_3, a_4, a_5, a_6, a_7

# -----------------------------------------------------------------------------------------------------------------------------------------------------

# Valores según el método de cálculo elegido
if metodo_elegido == "Analítico":
    t, x_t, vel_t, acel_t = m_analitico(m, x_inicial, vel_inicial, k, damp_ratio, t_max)[:4]
    c_crit, w, w_d, f_d, T_d, A, fi = m_analitico(m, x_inicial, vel_inicial, k, damp_ratio, t_max)[4:]
elif metodo_elegido == "Beta de Newmark":
    t, x_t, vel_t, acel_t = m_betanewmark(m, x_inicial, vel_inicial, k, damp_ratio, t_max)[:4]
    a_0, a_1, a_2, a_3, a_4, a_5, a_6, a_7 = m_betanewmark(m, x_inicial, vel_inicial, k, damp_ratio, t_max)[4:]

# Columnas de streamlit
col1, col2 = st.columns([3, 1])

with col1:
    # Ploteo de las funciones

    fig, ax = plt.subplots(3, 1, figsize = (20, 12), facecolor= 'silver')

    if damp_ratio == 0:
        aux_str = "No "
    else:
        aux_str = ""
    fig.suptitle("Vibración Libre " + aux_str + "Amortiguada", fontweight = 'bold', fontsize= 20)
    text_color = 'white'
    for i in range(3):
        ax[i].set_facecolor('k')
        ax[i].axhline(y=0, c='lightgrey', lw= 0.5)
        ax[i].grid(True, axis= 'x', c= 'grey', lw= 0.5)

    ax[0].plot(t, x_t, c='mediumvioletred')
    ax[0].set_title(f"$k = {k}Kg/cm$\t $m = {m}Kg$\t $Damping Ratio = {damp_ratio}$\t $X_0= {x_inicial}cm$\t $V_0= {vel_inicial}cm/s$")
    ax[0].set_ylabel("$Desplazamiento (cm)$")
    # Ploteado de T
    # ax[0].plot([t1, t2], [A/2, A/2], c='teal')
    # ax[0].vlines(x= t1, ymin=A/3, ymax= A, color='teal', lw= 0.8)
    # ax[0].vlines(x= t2, ymin=A/3, ymax= A, color='teal', lw= 0.8)
    # ax[0].annotate(f"T= ${np.round(T, 3)} s$", xy= ((t1+t2)/2, 0.53*A), xytext= ((-25, 0)), textcoords= ('offset points'), c= text_color)

    # # Ploteado de A
    # ax[0].plot([t3, t3], [0, -A], c='teal')
    # ax[0].hlines(y= 0, xmin= 0.95*t3, xmax= 1.05*t3, color='teal', lw= 0.8)
    # ax[0].hlines(y= -A, xmin= 0.95*t3, xmax= 1.05*t3, color='teal', lw= 0.8)
    # ax[0].annotate(f"A= ${np.round(A, 3)} cm$", xy= (t3, -0.7*A), xytext= ((5, 0)), textcoords= ('offset points'), c= text_color)

    ax[1].plot(t, vel_t, c='darkmagenta')         
    ax[1].set_ylabel("$Velocidad (cm/s)$")
    ax[1].annotate("$Vel_{max}$" + f"= ${np.round(max(vel_t), 3)} cm/s$", xy= (0.8*max(t), 0.7*max(vel_t)), xytext= ((0, 0)), textcoords= ('offset points'), c= text_color)

    ax[2].plot(t, acel_t, c='darkviolet')
    ax[2].set_xlabel("$t (s)$")
    ax[2].set_ylabel("$Aceleración (cm/s^2)$")
    ax[2].annotate("$Acel_{max}$" + f"= ${np.round(max(acel_t), 3)} cm/s^2$", xy= (0.8*max(t), 0.7*max(acel_t)), xytext= ((0, 0)), textcoords= ('offset points'), c= text_color)

    st.write(fig)

with col2:
    if metodo_elegido == "Analítico":
        st.write(f"Amortiguamiento crítico: {c_crit:.3f} $Kgf.s$")
        st.write(f"Frecuencia angular natural: {w:.3f} $rad/s$")
        st.write(f"Frecuencia angular amortiguada: {w_d:.3f} $rad/s$")
        st.write(f"Frecuencia natural: {f_d:.3f} $ciclos/s$")
        st.write(f"Periodo narutal: {T_d:.3f} $s$")
        st.write(f"Amplitud máxima: {A:.3f} $cm$")
        st.write(f"Angulo inicial: {fi:.3f} $rad$")
                
    elif metodo_elegido == "Beta de Newmark":
        st.write(f"$a_0: {a_0}$")
        st.write(f"$a_1: {a_1}$")
        st.write(f"$a_2: {a_2}$")
        st.write(f"$a_3: {a_3}$")
        st.write(f"$a_4: {a_4}$")
        st.write(f"$a_5: {a_5}$")
        st.write(f"$a_6: {a_6}$")
        st.write(f"$a_7: {a_7}$")