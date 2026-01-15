#!/usr/bin/env python
# coding: utf-8

# ## Analisis tienda de videojuegos Online ICE

# Estudio para la tienda online Ice con datos del 2016, que vende videojuegos por todo el mundo. Las reseñas de usuarios y expertos, los géneros, las plataformas (por ejemplo, Xbox o PlayStation) y los datos históricos sobre las ventas de juegos están disponibles en fuentes abiertas. Se identifican patrones que determinen si un juego tiene éxito o no. Esto te permitirá detectar proyectos prometedores y planificar campañas publicitarias.
# 

# **Paso 1. Abre el archivo de datos y estudia la información general**

# In[9]:


import pandas as pd
df = pd.read_csv('/datasets/games.csv')
print(df.head())
print(df.info())


# **Paso 2. Prepara los datos**

# In[11]:


df.columns = df.columns.str.lower()
print(df.columns)


# In[18]:


print(df['year_of_release'].unique())
df['year_of_release'] = pd.to_numeric(df['year_of_release'], errors='coerce').astype('Int64')


# ***year_of_release*** representa un año, por lo que debe ser numérico entero. Se usa Int64 para permitir valores nulos (NaN).

# In[12]:


print(df.isna().sum())

# Columnas con más nulos: critic_score, user_score, rating
# Rellenar user_score donde hay 'tbd'
df['user_score'] = df['user_score'].replace('tbd', pd.NA)

# Convertir a numérico
df['user_score'] = pd.to_numeric(df['user_score'], errors='coerce')

# Rellenar critic_score y user_score con la media por plataforma y género (opcional)
df['critic_score'] = pd.to_numeric(df['critic_score'], errors='coerce')


# tbd significa que el puntaje aún no ha sido asignado este se trata como NaN.
# 
# Las columnas como name, genre, rating pueden tener nulos porque:
# 
# El juego aún no ha sido clasificado, datos no disponibles, juegos no publicados o con baja visibilidad.

# In[16]:


df['total_sales'] = df[['na_sales', 'eu_sales', 'jp_sales', 'other_sales']].sum(axis=1)
print(f"La venta total es {df['total_sales'].sum()}")


# **Paso 3. Analiza los datos**

# In[ ]:


import matplotlib.pyplot as plt
import seaborn as sns

# Conteo de juegos por año
games_per_year = df['year_of_release'].value_counts().sort_index()

# Gráfico
plt.figure(figsize=(12,6))
games_per_year.plot(kind='bar')
plt.title('Cantidad de juegos lanzados por año')
plt.xlabel('Año de lanzamiento')
plt.ylabel('Cantidad de juegos')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()


# In[20]:


# Ventas totales por plataforma
platform_sales = df.groupby('platform')['total_sales'].sum().sort_values(ascending=False)

# Top 10 plataformas
top_platforms = platform_sales.head(10)

# Gráfico
plt.figure(figsize=(10,5))
top_platforms.plot(kind='bar')
plt.title('Ventas globales por plataforma')
plt.ylabel('Ventas globales (millones)')
plt.grid(True)
plt.xticks(rotation=45)
plt.show()


# In[21]:


# Filtrar datos desde el año  2001
df_recent = df[df['year_of_release'] >= 2001]

# Agrupar por año y plataforma
platform_year = df_recent.groupby(['year_of_release', 'platform'])['total_sales'].sum().unstack().fillna(0)

# Gráfico
platform_year.plot(figsize=(16,8))
plt.title('Ventas globales por plataforma a lo largo del tiempo')
plt.xlabel('Año')
plt.ylabel('Ventas globales (millones)')
plt.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
plt.grid(True)
plt.show()


# In[22]:


# Tomar solo últimos 5 años como referencia (2012–2016)
df_life = df[df['year_of_release'] >= 2012]

# Ventas totales por plataforma en ese período
recent_sales = df_life.groupby('platform')['total_sales'].sum().sort_values(ascending=False)
print(recent_sales)


# In[23]:


# Selección de plataformas activas
relevant_platforms = ['PS4', 'XOne', '3DS', 'WiiU', 'PC']

# Boxplot
plt.figure(figsize=(10,6))
sns.boxplot(data=df[df['platform'].isin(relevant_platforms)], x='platform', y='total_sales')
plt.title('Distribución de ventas por plataforma')
plt.ylabel('Ventas globales (millones)')
plt.grid(True)
plt.show()


# In[24]:


#Correlación entre reseñas y ventas PS4
ps4_data = df[(df['platform'] == 'PS4') & (~df['user_score'].isna()) & (~df['critic_score'].isna())]

# Gráfico de dispersión
plt.figure(figsize=(14,5))

# Reseñas de usuarios
plt.subplot(1, 2, 1)
sns.scatterplot(data=ps4_data, x='user_score', y='total_sales')
plt.title('PS4: Ventas vs Reseñas de Usuarios')

# Reseñas de críticos
plt.subplot(1, 2, 2)
sns.scatterplot(data=ps4_data, x='critic_score', y='total_sales')
plt.title('PS4: Ventas vs Reseñas de Críticos')

plt.tight_layout()
plt.show()

# Correlaciones
print("Correlación usuario - ventas:", ps4_data['user_score'].corr(ps4_data['total_sales']))
print("Correlación crítico - ventas:", ps4_data['critic_score'].corr(ps4_data['total_sales']))


# <div class="alert alert-block alert-success">
#     <b>Comentario del revisor</b> <a class="tocSkip"></a>
#     
# Excelente forma de analizar la relación entre las ventas y las scores

# In[30]:


#Comparar ventas de mismos juegos en distintas plataformas
df_filtered = df.dropna(subset=['name', 'platform', 'na_sales', 'eu_sales', 'jp_sales', 'other_sales'])

# Buscar juegos duplicados (mismo nombre en varias plataformas)
multi_platform_games = df_filtered[df_filtered.duplicated('name', keep=False)]
pivot = multi_platform_games.pivot_table(
    index='name',
    columns='platform',
    values='total_sales',
    aggfunc='sum',  # puede haber múltiples entradas por juego+plataforma
    fill_value=0
)
pivot[pivot.gt(0).sum(axis=1) > 1].head(10)


# In[28]:


#Distribución y rentabilidad por género
genre_counts = df['genre'].value_counts()

# Ventas promedio por género
genre_sales = df.groupby('genre')['total_sales'].mean().sort_values(ascending=False)

# Gráfico de ambos
plt.figure(figsize=(14,5))

plt.subplot(1,2,1)
genre_counts.plot(kind='bar')
plt.title('Cantidad de juegos por género')
plt.xticks(rotation=45)

plt.subplot(1,2,2)
genre_sales.plot(kind='bar', color='green')
plt.title('Promedio de ventas globales por género')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# **Paso 4. Crea un perfil de usuario para cada región**

# In[34]:


#Principales plataformas por región
platform_na = df.groupby('platform')['na_sales'].sum().sort_values(ascending=False).head(5)
platform_eu = df.groupby('platform')['eu_sales'].sum().sort_values(ascending=False).head(5)
platform_jp = df.groupby('platform')['jp_sales'].sum().sort_values(ascending=False).head(5)

print("Top 5 plataformas en Norteamérica:\n", platform_na)
print("\nTop 5 plataformas en Europa:\n", platform_eu)
print("\nTop 5 plataformas en Japón:\n", platform_jp)


# In[35]:


#Principales géneros por región
genre_na = df.groupby('genre')['na_sales'].sum().sort_values(ascending=False).head(5)
genre_eu = df.groupby('genre')['eu_sales'].sum().sort_values(ascending=False).head(5)
genre_jp = df.groupby('genre')['jp_sales'].sum().sort_values(ascending=False).head(5)

print("Top 5 géneros en Norteamérica:\n", genre_na)
print("\nTop 5 géneros en Europa:\n", genre_eu)
print("\nTop 5 géneros en Japón:\n", genre_jp)


# Shooters y deportes suelen dominar en NA y EU.
# 
# Japón podría favorecer RPGs o géneros más localizados.

# In[36]:


#Clasificación ESRB y su impacto por región
df_rated = df.dropna(subset=['rating'])

# Agrupar por clasificación y región
esrb_na = df_rated.groupby('rating')['na_sales'].sum().sort_values(ascending=False)
esrb_eu = df_rated.groupby('rating')['eu_sales'].sum().sort_values(ascending=False)
esrb_jp = df_rated.groupby('rating')['jp_sales'].sum().sort_values(ascending=False)

print("Ventas por ESRB en NA:\n", esrb_na)
print("\nVentas por ESRB en EU:\n", esrb_eu)
print("\nVentas por ESRB en JP:\n", esrb_jp)


# Norteamérica: Xbox y PlayStation dominan, gustan los shooters y deportes, fuerte presencia de juegos Mature.
# 
# Europa: Similar a NA pero con menos Xbox, shooters/deportes también populares.
# 
# Japón: 3DS y PS Vita dominan, RPGs y plataformas muy vendidos, menor presencia de juegos Mature.

# **Paso 5. Prueba las siguientes hipótesis:**

# In[40]:


from scipy import stats
import pandas as pd

# Asegurar que user_score sea numérico
df['user_score'] = pd.to_numeric(df['user_score'], errors='coerce')

# Filtrar datos válidos
df_valid = df.dropna(subset=['platform', 'user_score'])

# Extraer puntuaciones de usuarios para XOne y PC
xone_scores = df_valid[df_valid['platform'] == 'XOne']['user_score']
pc_scores   = df_valid[df_valid['platform'] == 'PC']['user_score']

# Verificar tamaños de muestra
print(f"Muestras - XOne: {len(xone_scores)}, PC: {len(pc_scores)}")

# Establecer valor de significancia
alpha = 0.05


# ###  **Hipótesis: Comparar calificaciones promedio entre Xbox One y PC**
# 
# Hipótesis nula H₀: Las calificaciones promedio de los usuarios para Xbox One y PC son iguales.
# 
# Hipótesis alternativa H₁: Las calificaciones promedio de los usuarios para Xbox One y PC son diferentes.

# In[42]:


df['user_score'] = pd.to_numeric(df['user_score'], errors='coerce')

# Eliminar valores ausentes
df_valid = df.dropna(subset=['platform', 'user_score'])

# Filtrar plataformas relevantes
xone_scores = df_valid[df_valid['platform'] == 'XOne']['user_score']
pc_scores = df_valid[df_valid['platform'] == 'PC']['user_score']

# Comprobar que hay suficientes datos
print(f"Muestras - XOne: {len(xone_scores)}, PC: {len(pc_scores)}")

# Establecer alfa
alpha = 0.05

# Prueba t de Welch (varianzas desiguales)
t_stat1, p_value1 = stats.ttest_ind(xone_scores, pc_scores, equal_var=False)

print(f"T-statistic: {t_stat1:.3f}, P-value: {p_value1:.3f}")
if p_value1 < alpha:
    print("Rechazamos la hipótesis nula: Las medias son significativamente diferentes.")
else:
    print("No se puede rechazar la hipótesis nula: Las medias pueden ser iguales.")


# Es una prueba bilateral (two-tailed), ya que no asumimos de antemano qué plataforma tiene mejor puntuación.
# Comparamos dos grupos independientes (dos plataformas).
# 
# La variable de interés (user_score) es cuantitativa y continua.
# 
# Usamos equal_var=False porque las varianzas pueden ser diferentes (prueba de Welch).
# 
# Para Xbox One vs PC, no se puede rechazar la hipótesis nula (p=0.23): las calificaciones promedio podrían ser iguales

# **Paso 6. Escribe una conclusión general**

# **1. Preparación de los datos**
# Se trabajó con un conjunto de datos históricos de ventas de videojuegos hasta diciembre de 2016. Durante la preparación:
# 
# Se normalizaron los nombres de las columnas.
# 
# Se convirtieron las fechas y puntajes a tipos adecuados.
# 
# Se trataron valores faltantes, especialmente los puntajes de usuario marcados como "tbd".
# 
# Se calculó una nueva columna total_sales como la suma de las ventas por región.
# 
# **2. Análisis de tendencias**
# La mayor cantidad de juegos fue lanzada entre 2006 y 2016. Años anteriores presentan datos insuficientes.
# 
# Las plataformas más exitosas en el período reciente (2012–2016) fueron PS4, XOne, y 3DS.
# 
# El ciclo de vida promedio de una plataforma es de unos 10 años.
# 
# Los géneros más populares en volumen fueron Action, Sports y Shooter. Sin embargo, géneros como RPG mostraron altas ventas en mercados específicos como Japón.
# 
# El análisis de correlación muestra que las reseñas de críticos tienen una correlación moderada con las ventas en plataformas como PS4, mientras que las reseñas de usuarios tienen una correlación más débil.
# 
# **3. Perfil regional**
# Se identificaron claras diferencias entre regiones:
# 
# Norteamérica (NA):
# 
# Domina Xbox y PS4.
# 
# Géneros líderes: Shooter y Sports.
# 
# Clasificación ESRB “Mature” tiene alta presencia.
# 
# Europa (EU):
# 
# Preferencias similares a NA, pero mayor presencia de PlayStation.
# 
# Géneros populares: Sports, Action.
# 
# Clasificación ESRB “Mature” también es fuerte.
# 
# Japón (JP):
# 
# Consolas portátiles como 3DS y PS Vita lideran.
# 
# Género dominante: Role-Playing (RPG).
# 
# Se prefiere contenido clasificado como “Everyone” o “Teen”.
# 
# **4. Pruebas de hipótesis**
# Las calificaciones promedio de los usuarios entre Xbox One y PC son iguales.
# 
# Resultado: No se puede rechazar la hipótesis nula → las calificaciones podrían ser iguales (p > 0.05).
# 
# 
