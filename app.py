import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(page_title="Métodos Numéricos", layout="wide")

# --- LÓGICA MATEMÁTICA ---

def evaluar_funcion(funcion_str, x):
    # Entorno seguro para evaluar funciones matemáticas
    allowed_names = {k: v for k, v in np.__dict__.items() if isinstance(v, (np.ufunc, int, float))}
    allowed_names.update({'x': x, 'e': np.e, 'pi': np.pi})
    try:
        # Reemplazar ^ por ** para que Python entienda potencias
        funcion_str = funcion_str.replace("^", "**")
        return eval(funcion_str, {"__builtins__": {}}, allowed_names)
    except Exception as e:
        return None

def calcular_r2(y_real, y_pred):
    ss_res = np.sum((y_real - y_pred) ** 2)
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
    if ss_tot == 0: return 0, 0
    r2 = 1 - (ss_res / ss_tot)
    r = np.sqrt(abs(r2))
    return r, r2

# --- MÉTODOS DE RAÍCES ---
def metodo_biseccion(func_str, a, b, tol):
    historial = []
    fa = evaluar_funcion(func_str, a)
    fb = evaluar_funcion(func_str, b)
    
    if fa is None or fb is None: return None, "Error en la función", []

    if fa * fb >= 0:
        return None, "El intervalo no encierra una raíz (f(a)*f(b) >= 0)", []
    
    xr = a
    error = 100
    iteracion = 0
    max_iter = 100
    
    while error > tol and iteracion < max_iter:
        xr_old = xr
        xr = (a + b) / 2
        fxr = evaluar_funcion(func_str, xr)
        
        if xr != 0: error = abs((xr - xr_old)/xr) * 100
        
        historial.append({"Iter": iteracion+1, "a": a, "b": b, "xr": xr, "f(xr)": fxr, "Error(%)": error})
        
        if evaluar_funcion(func_str, a) * fxr < 0:
            b = xr
        else:
            a = xr
        iteracion += 1
    return xr, error, pd.DataFrame(historial)

def metodo_newton(func_str, x0, tol):
    historial = []
    xi = x0
    error = 100
    iteracion = 0
    h = 1e-5 # Paso para derivada numérica
    
    while error > tol and iteracion < 100:
        xi_old = xi
        f_xi = evaluar_funcion(func_str, xi)
        if f_xi is None: return None, "Error evaluando función", []
        
        # Derivada aproximada
        df_xi = (evaluar_funcion(func_str, xi+h) - evaluar_funcion(func_str, xi-h)) / (2*h)
        
        if df_xi == 0: return None, "Derivada cero", []
        
        xi = xi - f_xi/df_xi
        if xi != 0: error = abs((xi - xi_old)/xi) * 100
        
        historial.append({"Iter": iteracion+1, "xi": xi, "f(xi)": f_xi, "Error(%)": error})
        iteracion += 1
        
    return xi, error, pd.DataFrame(historial)

# --- INTERFAZ GRAFICA CON STREAMLIT ---

# BARRA LATERAL (Sidebar)
st.sidebar.title("Navegación")
opcion = st.sidebar.radio("Ir a:", ["Inicio / Acerca de", "Raíces Reales", "Interpolación", "Ajuste de Curvas"])

if opcion == "Inicio / Acerca de":
    st.title("🔢 Análisis de Técnicas Numéricas")
    st.subheader("Proyecto Final")
    
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/Python-logo-notext.svg/1200px-Python-logo-notext.svg.png", width=100)
    
    st.markdown("""
    ### Corporación Universitaria del Caribe
    **Facultad de Ciencias Básicas, Ingeniería y Arquitectura**
    
    Este software permite evaluar, graficar y comparar diferentes métodos numéricos.
    
    **Autores:**
    * Jorge Artuz Herrera
    * Juan Arrieta Acosta
    * Oscar Meza Rivera
    
    **Docente:** Ing. Carlos Cohen M.
    
    ---
    **Instrucciones:** Seleccione un módulo en el menú de la izquierda para comenzar.
    """)

elif opcion == "Raíces Reales":
    st.header("📍 Localización de Raíces Reales")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Configuración")
        funcion = st.text_input("Función f(x):", "x^3 - x - 1")
        metodo = st.selectbox("Método:", ["Bisección", "Newton-Raphson"])
        
        tol = st.number_input("Tolerancia (%):", value=0.1, step=0.01)
        
        if metodo == "Bisección":
            a = st.number_input("Límite inferior (a):", value=1.0)
            b = st.number_input("Límite superior (b):", value=2.0)
        else:
            x0 = st.number_input("Valor inicial (x0):", value=1.5)
            
        calcular = st.button("Calcular Raíz")
        
    with col2:
        if calcular:
            xr = None
            if metodo == "Bisección":
                xr, err, df = metodo_biseccion(funcion, a, b, tol)
            elif metodo == "Newton-Raphson":
                xr, err, df = metodo_newton(funcion, x0, tol)
            
            if xr is not None:
                st.success(f"Raíz encontrada: **{xr:.6f}** con error de **{err:.4f}%**")
                
                # Graficar
                fig, ax = plt.subplots()
                x_vals = np.linspace(xr - 2, xr + 2, 100)
                y_vals = [evaluar_funcion(funcion, x) for x in x_vals]
                
                ax.plot(x_vals, y_vals, label=f"f(x)")
                ax.axhline(0, color='black', linewidth=1)
                ax.plot(xr, evaluar_funcion(funcion, xr), 'ro', label=f"Raíz {xr:.4f}")
                ax.grid(True)
                ax.legend()
                st.pyplot(fig)
                
                with st.expander("Ver tabla de iteraciones"):
                    st.dataframe(df)
            else:
                st.error(f"Error en el cálculo: {err}")

elif opcion == "Interpolación":
    st.header("📈 Interpolación y Extrapolación")
    
    st.info("Ingrese los puntos separados por comas.")
    col1, col2 = st.columns(2)
    x_input = col1.text_input("Valores X:", "0, 1, 2, 4")
    y_input = col2.text_input("Valores Y:", "1, 3, 2, 5")
    
    if st.button("Interpolar"):
        try:
            x_pts = np.array([float(x) for x in x_input.split(',')])
            y_pts = np.array([float(y) for y in y_input.split(',')])
            
            if len(x_pts) != len(y_pts):
                st.error("X e Y deben tener la misma cantidad de datos.")
            else:
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.scatter(x_pts, y_pts, color='red', s=100, label="Datos Originales", zorder=5)
                
                x_range = np.linspace(min(x_pts)-1, max(x_pts)+1, 100)
                poly = lagrange(x_pts, y_pts)
                y_lagrange = poly(x_range)
                
                ax.plot(x_range, y_lagrange, '--', label="Interpolación Lagrange")
                
                ax.grid(True, linestyle='--', alpha=0.6)
                ax.legend()
                ax.set_title("Gráfica de Interpolación")
                st.pyplot(fig)
                st.write("**Polinomio resultante (Lagrange):**")
                st.code(str(poly))
                
        except Exception as e:
            st.warning("Revise los datos ingresados.")

elif opcion == "Ajuste de Curvas":
    st.header("📊 Ajuste de Curvas (Regresión)")
    
    st.markdown("Ingrese sus datos experimentales para comparar modelos.")
    
    c1, c2 = st.columns(2)
    x_in = c1.text_input("Datos X:", "1, 2, 3, 4, 5, 6, 7")
    y_in = c2.text_input("Datos Y:", "0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5")
    
    st.subheader("Modelos a comparar:")
    col_chk1, col_chk2, col_chk3 = st.columns(3)
    chk_lineal = col_chk1.checkbox("Lineal", value=True)
    chk_poly = col_chk2.checkbox("Polinómico (Grado 2)", value=True)
    chk_exp = col_chk3.checkbox("Exponencial")
    chk_log = col_chk1.checkbox("Logarítmico")
    chk_pot = col_chk2.checkbox("Potencial")
    
    if st.button("Calcular y Comparar"):
        try:
            x = np.array([float(i) for i in x_in.split(',')])
            y = np.array([float(i) for i in y_in.split(',')])
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(x, y, color='black', label='Datos Experimentales', s=80)
            
            x_plot = np.linspace(min(x), max(x), 200)
            resultados = []
            
            if chk_lineal:
                coeffs = np.polyfit(x, y, 1)
                p = np.poly1d(coeffs)
                y_pred = p(x)
                r, r2 = calcular_r2(y, y_pred)
                ax.plot(x_plot, p(x_plot), label=f'Lineal ($R^2={r2:.3f}$)')
                resultados.append(["Lineal", f"y = {coeffs[0]:.4f}x + {coeffs[1]:.4f}", r, r2])

            if chk_poly:
                coeffs = np.polyfit(x, y, 2)
                p = np.poly1d(coeffs)
                y_pred = p(x)
                r, r2 = calcular_r2(y, y_pred)
                ax.plot(x_plot, p(x_plot), label=f'Polinómico G2 ($R^2={r2:.3f}$)')
                resultados.append(["Polinómico G2", "Polinomio Grado 2", r, r2])
                
            if chk_exp:
                if np.any(y <= 0):
                    st.warning("El ajuste exponencial requiere Y > 0")
                else:
                    coeffs = np.polyfit(x, np.log(y), 1)
                    a = np.exp(coeffs[1])
                    b = coeffs[0]
                    y_calc = a * np.exp(b * x_plot)
                    y_pred = a * np.exp(b * x)
                    r, r2 = calcular_r2(y, y_pred)
                    ax.plot(x_plot, y_calc, label=f'Exponencial ($R^2={r2:.3f}$)')
                    resultados.append(["Exponencial", f"y = {a:.4f}e^({b:.4f}x)", r, r2])

            if chk_pot:
                if np.any(x <= 0) or np.any(y <= 0):
                    st.warning("El ajuste potencial requiere X > 0 e Y > 0")
                else:
                    coeffs = np.polyfit(np.log(x), np.log(y), 1)
                    a = np.exp(coeffs[1])
                    b = coeffs[0]
                    y_calc = a * (x_plot ** b)
                    y_pred = a * (x ** b)
                    r, r2 = calcular_r2(y, y_pred)
                    ax.plot(x_plot, y_calc, label=f'Potencial ($R^2={r2:.3f}$)')
                    resultados.append(["Potencial", f"y = {a:.4f}x^{b:.4f}", r, r2])
            
            if chk_log:
                if np.any(x <= 0):
                    st.warning("El ajuste logarítmico requiere X > 0")
                else:
                    coeffs = np.polyfit(np.log(x), y, 1)
                    b = coeffs[0]
                    a = coeffs[1]
                    y_calc = a + b * np.log(x_plot)
                    y_pred = a + b * np.log(x)
                    r, r2 = calcular_r2(y, y_pred)
                    ax.plot(x_plot, y_calc, label=f'Logarítmico ($R^2={r2:.3f}$)')
                    resultados.append(["Logarítmico", f"y = {a:.4f} + {b:.4f}ln(x)", r, r2])

            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_title("Comparación Gráfica de Métodos")
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.5)
            
            st.pyplot(fig)
            
            st.subheader("Tabla de Resultados")
            df_res = pd.DataFrame(resultados, columns=["Método", "Ecuación", "R", "R^2"])
            st.table(df_res)
            
            if not df_res.empty:
                best_idx = df_res["R^2"].idxmax()
                st.success(f"📌 Conclusión: El mejor ajuste es el **{df_res.loc[best_idx, 'Método']}**.")

        except Exception as e:
            st.error(f"Error en los datos: {e}")