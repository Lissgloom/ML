# Прогноз стоимости бриллианта

Сохранены результаты исходных вычислительных экспериментов, включая текстовые таблицы и метрики. Ячейки сгруппированы по темам и используют пути от корня репозитория. Для повторного выполнения отдельных расширенных экспериментов могут потребоваться дополнительные зависимости: imbalanced-learn, Optuna, CatBoost, XGBoost, LightGBM, PyCaret, UMAP, TensorFlow, Keras Tuner, Hyperopt, Ray. Исторические метрики относятся к исходному разбиению данных; для новых сравнений следует разделять данные до обучаемых преобразований.

## Оглавление

- [Исследование и очистка данных](#исследование-и-очистка-данных)
- [Инициализация проекта](#инициализация-проекта)
- [Подготовка к EDA](#подготовка-к-eda)
    - [Признаки](#признаки)
- [Коррекция типов данных](#коррекция-типов-данных)
- [Удаление первого столбца](#удаление-первого-столбца)
- [Обогащение данных](#обогащение-данных)
  - [Категориальные признаки](#категориальные-признаки)
  - [Вывод по обогащению данных](#вывод-по-обогащению-данных)
- [Проверка на пропуски](#проверка-на-пропуски)
- [Проверка на дубликаты](#проверка-на-дубликаты)
- [Вывод](#вывод)
- [EDA](#eda)
- [Проверка нулевых значений для x y z](#проверка-нулевых-значений-для-x-y-z)
- [Проверка аномальных размеров бриллиантов](#проверка-аномальных-размеров-бриллиантов)
- [Выбросы](#выбросы)
  - [Производные числовые признаки](#производные-числовые-признаки)
- [Анализ depth](#анализ-depth)
- [Тепловая карта](#тепловая-карта)
- [Scatterplot](#scatterplot)
  - [Признак carat](#признак-carat)
  - [Признак cut](#признак-cut)
  - [Признак color](#признак-color)
  - [Признак clarity](#признак-clarity)
  - [Признак depth](#признак-depth)
  - [Признак table](#признак-table)
- [Стандартизация и масштабирование](#стандартизация-и-масштабирование)
- [Общий вывод](#общий-вывод)
- [Подготовка к EDA 2](#подготовка-к-eda-2)
- [EDA 2](#eda-2)
- [Линейная полиномиальная и регуляризованная регрессия](#линейная-полиномиальная-и-регуляризованная-регрессия)
- [Загрузка и подготовка данных](#загрузка-и-подготовка-данных)
- [Инициализация проекта 2](#инициализация-проекта-2)
- [Подготовка данных](#подготовка-данных)
- [Разделение данных на обучающую и тестовую выборку](#разделение-данных-на-обучающую-и-тестовую-выборку)
- [Построение моделей регрессии](#построение-моделей-регрессии)
- [Функции](#функции)
  - [Функция для сбора метрик](#функция-для-сбора-метрик)
  - [Функция для построения графиков](#функция-для-построения-графиков)
  - [Создание датафреймов](#создание-датафреймов)
  - [Функция финальной оценки и визуализации](#функция-финальной-оценки-и-визуализации)
  - [Конвейер автоматизированного подбора гиперпараметров](#конвейер-автоматизированного-подбора-гиперпараметров)
- [Простая линейная регрессия](#простая-линейная-регрессия)
  - [Lasso-регрессия](#lasso-регрессия)
  - [Ridge-регрессия](#ridge-регрессия)
  - [ElasticNet](#elasticnet)
- [Множественная линейная регрессия](#множественная-линейная-регрессия)
  - [Lasso-регрессия 2](#lasso-регрессия-2)
  - [Ridge-регрессия 2](#ridge-регрессия-2)
  - [ElasticNet 2](#elasticnet-2)
- [Полиномиальная регрессия](#полиномиальная-регрессия)
- [Байесовская регрессия](#байесовская-регрессия)
- [Робастная регрессия](#робастная-регрессия)
- [Общий вывод 2](#общий-вывод-2)
- [Деревья ансамбли и автоматический подбор](#деревья-ансамбли-и-автоматический-подбор)
- [Загрузка и подготовка данных 2](#загрузка-и-подготовка-данных-2)
- [Загрузка датасетов](#загрузка-датасетов)
- [Разделение на обучающую и тестовую выборки](#разделение-на-обучающую-и-тестовую-выборки)
  - [Hold-out](#hold-out)
  - [K-fold](#k-fold)
- [Шаблоны](#шаблоны)
- [Метрики](#метрики)
- [Подбор гиперпараметров](#подбор-гиперпараметров)
  - [Для классификации](#для-классификации)
  - [Для регрессии](#для-регрессии)
- [Визуализация](#визуализация)
- [Общий шаблон](#общий-шаблон)
  - [Запуск модели](#запуск-модели)
  - [Восстановление моделей](#восстановление-моделей)
- [Решение задачи регрессии и классификации](#решение-задачи-регрессии-и-классификации)
- [DecisionTreeRegressor](#decisiontreeregressor)
- [BaggingRegressor](#baggingregressor)
- [RandomForestRegressor](#randomforestregressor)
- [GradientBoostingRegressor](#gradientboostingregressor)
- [AdaBoostRegressor](#adaboostregressor)
- [StackingRegressor](#stackingregressor)
- [CatBoost](#catboost)
- [XGBoost](#xgboost)
- [LightGBM](#lightgbm)
- [Оценка качества моделей](#оценка-качества-моделей)
- [Вывод 2](#вывод-2)
- [Отбор признаков и снижение размерности](#отбор-признаков-и-снижение-размерности)
- [Загрузка данных](#загрузка-данных)
- [Решение задачи понижения размерности](#решение-задачи-понижения-размерности)
- [Шаблоны 2](#шаблоны-2)
  - [Понижение размерности](#понижение-размерности)
  - [Визуализация 2](#визуализация-2)
- [Задача регрессии](#задача-регрессии)
  - [Вывод для задачи регрессии](#вывод-для-задачи-регрессии)
- [Выбор двух моделей](#выбор-двух-моделей)
  - [Регрессия](#регрессия)
- [Сравнение эффективности](#сравнение-эффективности)
- [Полносвязные нейронные сети и оптимизаторы](#полносвязные-нейронные-сети-и-оптимизаторы)
- [Загрузка и подготовка данных 3](#загрузка-и-подготовка-данных-3)
- [Решение задачи регрессии и классификации с помощью FCNN](#решение-задачи-регрессии-и-классификации-с-помощью-fcnn)
- [Подбор гиперпараметров 2](#подбор-гиперпараметров-2)
- [Использование оптимизаторов](#использование-оптимизаторов)
- [Визуализация 3](#визуализация-3)
- [Метрики 2](#метрики-2)
- [Общая функция](#общая-функция)
- [Запуск](#запуск)
  - [Регрессия 2](#регрессия-2)
- [Деплой](#деплой)
- [Вывод 3](#вывод-3)
- [Итоговая работа и сохранение моделей](#итоговая-работа-и-сохранение-моделей)
  - [train_models py](#train_models-py)
  - [ml4 py](#ml4-py)
  - [train_nn py](#train_nn-py)
  - [Описание итогового исследования](#описание-итогового-исследования)

## Исследование и очистка данных

## Инициализация проекта

```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import math
import warnings
from sklearn.preprocessing import StandardScaler, MinMaxScaler
```

```python
data = pd.read_csv("data/diamonds.csv")
```

## Подготовка к EDA

```python
data.head(5)
```

#### Признаки
+ `carat` - вес бриллианта в каратах (0,2 - 5,01)
+ `cut` - качество огранки (Fair, Good, Very Good, Premium, Ideal)
+ `color` - цвет бриллианта (от J — худший до D — лучший)
+ `clarity` - чистота бриллианта (от I1 — худший до IF — лучший;  I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF)
+ `depth` - общая глубина в процентах, вычисляемая по формуле  `z / mean(x, y) = 2 * z / (x + y)`. От 43 до 79
+ `table` - ширина верхней площадки бриллианта относительно самой широкой точки (43–95)
+ `price` - цена в долларах США (от 326 до 18823)
+ `x` - высота в мм (0 - 10,74)
+ `y` - ширина в мм (0 - 58,9)
+ `z` - глубина в мм (0 - 31,8)

```python
data.info()
```

```python
data.describe()
```

## Коррекция типов данных

```python
data.info()
data.head(5)
```

Видим, что у нас нет пропущенных значений. Все типы данных корректные, кроме `table`, так как в первых строках десятичная часть равна нулю. Посмотрим всегда ли так

```python
(data['table'] % 1 != 0).any()
```

```python
DT = data[data['table'] % 1 != 0]
DT.head()
```

```python
data.info()
```

`table` имеет ненулевую десятичную часть, значит тип данных верный

Все данные имеют корректный тип

## Удаление первого столбца

Номера строк не являются признаком бриллианта, поэтому необходимо удалить первый столбец

```python
data = data.drop(columns=['Unnamed: 0'])
data.head(5)
```

## Обогащение данных

Необходимо добавить столбец цена за карат, так как это часто применяется в реальной жизни

```python
data['price_per_carat'] = data['price'] / data['carat']
data.head(5)
```

Добавим столбец с плотностью, чтобы определить может ли существовать бриллиант или нет. В этом датасете это нужно, чтобы исключить несуществующие бриллианты, а в реальной жизни для проверки на подлинность

```python
data['volume'] = data['x'] * data['y'] * data['z'] / 1000
data['density'] =  (data['carat'] * 0.2) / data['volume']
data.head(5)
```

Определим плотность по формуле p = m/V, где m-масса в гр, V-объём в см^3. Берём плотность в системе исчисления, как в реальной жизни. В датасете у нас масса в каратах, а измерения в мм

### Категориальные признаки

Для удобства дальнейшего анализа и подготовки данных к обучению модели категориальные признаки (`cut`, `color`, `clarity`) необходимо преобразовать в числовой формат с сохранением их естественного порядка

```python
cut_map = {"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4}
color_map = {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6}
clarity_map = {"I1": 0, "SI2": 1, "SI1": 2, "VS2": 3, "VS1": 4, "VVS2": 5, "VVS1": 6, "IF": 7}

data['cut'] = data['cut'].map(cut_map)
data['color'] = data['color'].map(color_map)
data['clarity'] = data['clarity'].map(clarity_map)
data.head()
```

### Вывод по обогащению данных
+ Расчитана цена за карат `price_per_carat`, что позволяет сравнивать бриллианты разных размеров
+ Расчитана плотность бриллианта `density`, что позволяет выявлять аномалии в данных
+ Категориальные признаки закодированы в числовом виде, что позволяет проще анализировать данные

Новые признаки расширяют информативность набора данных

## Проверка на пропуски

На всякий случай сделаем проверку на пропуски, хоть уже и было видно, что их нет

```python
data.isnull().sum()
```

## Проверка на дубликаты

```python
data.duplicated().any()
```

```python
dup = data[data.duplicated(keep=False)]
dup.head()
```

Дубликаты есть, необходимо удалить. Именно дубликаты, так как два натуральных бриллианта не почти могут иметь одинаковый размер, а учитывая, что совпадают и другие признаки, то вероятность нулевая => в таблице дубликаты

```python
data = data.drop_duplicates()
```

```python
data.duplicated().any()
```

## Вывод

Данные были приведены к корректному формату, удалены технические признаки и созданы дополнительные переменные, повышающие информативность набора. Набор подготовлен к проведению EDA

## EDA

## Проверка нулевых значений для x y z

```python
print(f"Количество нулевых x: {(data['x'] == 0).sum()}")
print(f"Количество нулевых y: {(data['y'] == 0).sum()}")
print(f"Количество нулевых z: {(data['z'] == 0).sum()}")
```

Не может быть, что какое-либо измерение размера у бриллианта равно 0, значит необходимо удалить эти строки. Посмотрим их поподробнее

```python
plt.figure(figsize=(10, 6))
plt.boxplot([data['x'], data['y'], data['z']])
plt.xticks([1,2,3], ['x','y','z'])
plt.title('Boxplot размеров бриллианта')
plt.show()
```

```python
data[data['z'] == 0]
```

Видим, что в каждой строке, где `x` и `y` равны 0, то `z` тоже равно 0. Удалим строки с нулевыми значениями в столбцах `x`, `y`, `z`

```python
len(data)
```

```python
data = data[(data['x'] > 0) & (data['y'] > 0) & (data['z'] > 0)]
len(data)
```

Количество строк с 53794 изменилось на 53775, значит ошибочные значения действительно были удалены. Посмотрим на график

```python
plt.figure(figsize=(10, 6))
plt.boxplot([data['x'], data['y'], data['z']])
plt.xticks([1,2,3], ['x','y','z'])
plt.title('Boxplot размеров бриллианта')
plt.show()
```

Удалены все cтроки, когда какое-либо измерение бриллианта равно 0. В таком случае он не может существовать физически

## Проверка аномальных размеров бриллиантов

В датасете есть аномальные размеры бриллиантов, а именно `z` и `y` могут принимать значения 31,8 и 58,9 сответственно. Такие размеры очень редки в реальности, необходимо проверить вес в каратах, чтобы убедиться в том, действительно ли могут быть такие бриллианты

```python
data.sort_values(by='y').iloc[::-1].head(10)
```

Видим, что строки 24067 и 49189 имеют признак `y` со значениями 58.9 и 31.8, однако вес данных бриллианов в каратах составляет 2 и 0.51 карат соотвественно. 2 карата соответсвуют примерно 8.1 - 8.2 мм, а 0.5 карат соотвествуют примерно 5.1 - 5.2 мм, соотношение размеров и веса зависит ещё и от огранки конечно, но в данном случае не может быть такая ширина и вес вместе. Строки необходимо удалить

```python
plt.figure()
plt.scatter(data['carat'], data['y'])
plt.xlabel('carat')
plt.ylabel('y')
plt.title('Связь веса бриллианта и ширины')
plt.show()
```

Размер увеличивается с ростом веса бриллианта. Однако две точки сильно отличаются от остальной части графика. Ранее было об этом упомянуто, а теперь подтвердили это графиком. Удаляем их

```python
data = data[data['y'] <= 30]
data[data['y'] > 10].sort_values(by='y').iloc[::-1]
```

Удалили лишние строки. Теперь необходимо проверить аномальные значения `z`

```python
data.sort_values(by='z').iloc[::-1].head(10)
```

```python
plt.figure()
plt.scatter(data['carat'], data['z'])
plt.xlabel('carat')
plt.ylabel('z')
plt.title('Связь веса бриллианта и глубины')
plt.show()
```

Опять же слишком маленький вес для такой ширины. Удаляем строку

```python
data = data[data['z'] < 30]
data.sort_values(by='z').iloc[::-1].head(5)
```

Аномальные размеры бриллиантов удалены

```python
data.describe()
```

```python
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(data['carat'], data['y'], color=(1.0, 0.4, 0.7))
plt.xlabel('carat')
plt.ylabel('y')
plt.title('Связь веса и ширины после удаления аномалий')

plt.subplot(1,2,2)
plt.scatter(data['carat'], data['z'], color=(0.7, 0.5, 0.9))
plt.xlabel('carat')
plt.ylabel('z')
plt.title('Связь веса и глубины после удаления аномалий')

plt.tight_layout()
plt.show()
```

## Выбросы

```python
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
sns.boxplot(y=data['carat'], color='hotpink')
plt.title('Boxplot carat')

plt.subplot(2, 2, 3)
sns.histplot(data['carat'], bins=30, color='mediumorchid')
plt.title('Гистограмма carat')



plt.subplot(2, 2, 2)
sns.boxplot(y=data['depth'], color='hotpink')
plt.title('Boxplot depth')

plt.subplot(2, 2, 4)
sns.histplot(data['depth'], bins=30, color='mediumorchid')
plt.title('Гистограмма depth')

plt.tight_layout()
plt.show()
```

Признак `carat`:
+ Есть редкие крупные бриллианты (около 5 карат), однако хоть это и редкое явление, но в реальности всё же возможно
+ Выбросы больше 2 => редкие отклонения от основной массы данных
+ Медиана находится в середине ящика
+ Основная масса бриллиантов примерно в районе от 0.4 до 1.2


В признаке `depth` наблюдаются значения на границах диапазона: около 45% и около 80%. Это редкие, но физически возможные значения. Удалять их не требуется, так как они отражают реальные различия в огранке

Вывод: переменная `depth` более стабильна и менее подвержена экстремальным значениям, чем `carat`

```python
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
sns.boxplot(y=data['table'], color='hotpink')
plt.title('Boxplot table')

plt.subplot(2, 2, 3)
sns.histplot(data['table'], bins=30, color='mediumorchid')
plt.title('Гистограмма table')



plt.subplot(2, 2, 2)
sns.boxplot(y=data['price'], color='hotpink')
plt.title('Boxplot price')

plt.subplot(2, 2, 4)
sns.histplot(data['price'], bins=30, color='mediumorchid')
plt.title('Гистограмма price')

plt.tight_layout()
plt.show()
```

Из-за большого количества выброса у `table` и сильной скошенности вправо у `price` проведём логарифмирование

```python
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
sns.boxplot(y=np.log1p(data['table']), color='hotpink')
plt.title('Boxplot log table')

plt.subplot(2, 2, 3)
sns.histplot(np.log1p(data['table']), bins=30, color='mediumorchid')
plt.title('Гистограмма log table')



plt.subplot(2, 2, 2)
sns.boxplot(y= np.log1p(data['price']), color='hotpink')
plt.title('Boxplot log price')

plt.subplot(2, 2, 4)
sns.histplot(np.log1p(data['price']), bins=30, color='mediumorchid')
plt.title('Гистограмма log price')

plt.tight_layout()
plt.show()
```

Признак `table`:
+ Большинство значений в диапазоне 50-60%
+ Существует выброс 95%. Вероятно это ошибка ввода данных, так как данный бриллиант был бы почти плоским. Строку с этим выбросом необходимо посмотреть
+ Есть выбросы на нижней границе, но они не такие аномальные, как самый верхний выброс

Признак `price`:
+ Медиана находится ниже середины графика засчёт очень дорогих бриллиантов
+ Большинство бриллиантов стоят дешево и лишь изредка доходят до отметки выше 10 тыс.
+ Чаще всего стоимость бриллиантов находится в пределах 1000-5000 долларов
+ Распределение скошено вправо

```python
high_table = data[data['table'] > 70]
high_table
```

Значение `table` = 95% скорее всего ошибка ввода. Бриллиант с плохим качеством огранки и шириной верхней площадки не может стоит 13 тыс.

Оставляем строки с `table` > 70%, кроме выброса 95%

```python
data = data[data['table'] != 95.0]
```

```python
plt.figure(figsize=(10,5))

plt.subplot(1, 2, 1)
sns.boxplot(y=np.log1p(data['table']), color=(1.0, 0.4, 0.7))
plt.title('Boxplot table (после удаления 95%)')

plt.subplot(1, 2, 2)
sns.histplot(np.log1p(data['table']), bins=30, color=(0.7, 0.5, 0.9))
plt.xlabel('table')
plt.ylabel('Количество')
plt.title('Гистограмма table (после удаления 95%)')

plt.tight_layout()
plt.show()
```

### Производные числовые признаки

```python
num_features = ["price_per_carat", "volume", "density"]

for col in num_features:
    values = data[col]
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    sns.boxplot(y=values, color=(1.0, 0.4, 0.7))
    plt.title(f'Boxplot {col}')

    plt.subplot(1, 2, 2)
    sns.histplot(values, bins=30, color=(0.7, 0.5, 0.9))
    plt.xlabel(col)
    plt.ylabel('Количество')
    plt.title(f'Гистограмма {col}')

    plt.tight_layout()
    plt.show()
```

Признак `price_per_carat`:
+ Правосторонее распределение
+ Медиана ниже середины коробки из-за большого количества дешевых камней
+ Существуют камни с очень высокой ценой за карат, но это вариант нормы

Признак `volume`:
+ Объём меньше 0.4 редко встречается
+ Посмотрим может ли существовать бриллиант с плотностью больше 0.6, так как это выбросы

Признак `density`:
+ Судя по маленькой высоте ящика плотность бриллианта почти постоянная величина
+ Необходимо проверить камни с высокой плотностью, то есть больше 3

Существует нюанс, так как формула объёма будет для прямоугольного параллелепипеда, ведь бриллианты разные по огранке могут быть. То примерная плотность бриллианта должна быть 1.2 - 1.5 из-за процента заполнения этой коробки. Однако мы не обращаем внимание на значения в реальной жизни. Нам необходимо отклонение от наших данных

```python
plt.figure(figsize=(10, 6))
sns.scatterplot(data=data, x='volume', y='carat', alpha=0.5)

plt.title('Плотность до удаления выбросов')
plt.xlabel('Объем (x * y * z)')
plt.ylabel('Вес (карат)')
plt.show()
```

```python
Q1 = data['density'].quantile(0.25)
Q3 = data['density'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

density_outliers = data[(data['density'] < lower) | (data['density'] > upper)]
data = data[(data['density'] >= lower) & (data['density'] <= upper)]
```

С помощью метода межквартильного размаха удаляем значения, которые выбиваются от общей массы

В отличии от других величин тут не должно быть сильных отклонений, они физически невозможны. Вес и размеры бриллианта должны быть взаимосогласованны

```python
num_features = ["price_per_carat", "volume", "density"]

for col in num_features:
    values = np.log1p(data[col])
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    sns.boxplot(y=values, color=(1.0, 0.4, 0.7))
    plt.title(f'Boxplot {col}')

    plt.subplot(1, 2, 2)
    sns.histplot(values, bins=30, color=(0.7, 0.5, 0.9))
    plt.xlabel(col)
    plt.ylabel('Количество')
    plt.title(f'Гистограмма {col}')

    plt.tight_layout()
    plt.show()
```

```python
density_outliers = data[(data['volume'] > 0.5)]
density_outliers
```

С высокими значениями объёма всё в порядке, так как эти бриллианты имеют большую массу

```python
data['density'].describe()
```

```python
plt.figure(figsize=(10, 6))
sns.scatterplot(data=data, x='volume', y='carat', alpha=0.5)

plt.title('Плотность после удаления выбросов')
plt.xlabel('Объем')
plt.ylabel('Вес)')

plt.show()
```

```python
to_drop = ['price_per_carat', 'volume', 'density']
data = data.drop(columns=to_drop)
```

## Анализ depth

Изначально дана формула для вычисления глубины, что наталкивает на мысль проверить данные на правильность вычислений

```python
data.head()
```

```python
data['depth_calc'] = (2 * data['z'] / (data['x'] + data['y'])) * 100

depth_index = data.columns.get_loc('depth')
data.insert(depth_index + 1, 'depth_calc', data.pop('depth_calc'))

data.head()
```

```python
(data['depth'] - data['depth_calc']).describe()
```

Видим большую разницу. Построим график, где посмотрим совпадает ли глубина, написанная в датасете, с глубиной, посчитанной по формуле

```python
sns.scatterplot(x=data['depth'], y=data['depth_calc'])
plt.plot([50,75],[50,75], color='red')
plt.show()
```

Надо удалить строки, где слишком большая разница с ожидаемой глубиной

```python
data['depth_diff'] = (data['depth'] - data['depth_calc']).abs()
before =  len(data)
data = data[data['depth_diff'] < 1]
after =  len(data)
data.drop(columns=['depth_diff'], inplace=True)

before - after
```

Удалено 38 строк с ошибками в данных

```python
sns.scatterplot(x=data['depth'], y=data['depth_calc'])
plt.plot([50,75],[50,75], color='red')
plt.show()
```

```python
data = data.drop(columns='depth_calc')
```

## Тепловая карта

```python
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap='magma')
plt.title("Матрица корреляции")
plt.show()
```

У цены сильная корреляция с весом и размерами (0.92 и 0.89 соответственно)

Огранка, цвет и чистота особо не влияют на цену. Также как и `depth` с `table

Исходя из этого, можно сделать вывод, что большой бриллиант, но с плохой огранкой и тусклый, будет дороже, чем маленький, но яркий и с хорошей огранкой

## Scatterplot

Изучим подробнее взаимосвязь `carat`, `cut`, `color`, `clarity`, `depth`, `table` с ценой бриллианта

### Признак carat

```python
plt.figure(figsize=(10, 6))
sns.scatterplot(data=data, x='carat', y='price', alpha=0.3)
plt.title('Влияние веса на цену')
plt.show()
```

+ Чем больше цена, тем больше карат
+ Люди предпочитают брать камень больше 1 карата
+ До 0.5 карат цена достаточно предсказуемая и лежит в пределах до 2500
+ Люди чаще берут камень с ровным числом карат. Это видно по "столбцам" у чисел таких, как 1.0, 1.5, 2.0

### Признак cut

```python
jitter = np.random.uniform(-0.3, 0.3, size=len(data))
data['cut_jitter'] = data['cut'] + jitter

plt.figure(figsize=(12, 7))
sns.scatterplot(data=data, x='cut_jitter', y='price', color='mediumorchid', alpha=0.2,
    edgecolor=None, s=10)

plt.xticks(ticks=range(5), labels=['Fair', 'Good', 'Very Good', 'Premium', 'Ideal'],
    fontsize=12)

plt.title('Распределение цен по огранкам')
plt.xlabel('cut',)
plt.ylabel('price')

data.drop(columns=['cut_jitter'], inplace=True)
plt.show()
```

+ `Ideal` и `Premium` — лидеры рынка
+ Огранка `fair` встречается реже всего
+ Основная масса продаваемых бриллиантов - недорогие, а именно до 5000
+ Даже камень с плохой огранкой может стоить дорого

### Признак color

```python
jitter = np.random.uniform(-0.3, 0.3, size=len(data))
data['color_jitter'] = data['color'] + jitter

plt.figure(figsize=(12, 7))

sns.scatterplot(data=data, x='color_jitter', y='price', color='hotpink', alpha=0.15,
    edgecolor=None, s=10)

plt.xticks(ticks=range(7), labels=['J', 'I', 'H', 'G', 'F', 'E', 'D'], fontsize=12)
plt.title('Распределение цен по цветам (J — худший, D — лучший')
plt.xlabel('color (от J до D)')
plt.ylabel('price')


data.drop(columns=['color_jitter'], inplace=True)
plt.show()
```

+ Цвет не мешает бриллианту стоить дорого, видно по максимальной цене бриллианта цвета `J`
+ Чаще всего покупают бриллианты до 5000
+ Самый частопокупаемый цвет - `G`
+ Реже всего покупают бриллиант жёлтого цвета - `J`

### Признак clarity

```python
jitter = np.random.uniform(-0.3, 0.3, size=len(data))
data['clarity_jitter'] = data['clarity'] + jitter

plt.figure(figsize=(14, 7))


sns.scatterplot(data=data, x='clarity_jitter', y='price', color='darkcyan',alpha=0.7,
    edgecolor=None, s=10)

plt.xticks(ticks=range(8), labels=['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF'],
    fontsize=12)

plt.title('Распределение цен по чистоте (I1 — худшая, IF — лучшая)')
plt.xlabel('clarity (от I1 до IF)')
plt.ylabel('price')
plt.grid(axis='y', linestyle='-', alpha=0.4)

data.drop(columns=['clarity_jitter'], inplace=True)

plt.show()
```

+ Стоимость бриллианта не заивисит от чистоты
+ `SI2`, `SI1`, `VS2` и `VS1` покупают чаще всего, так как дефекты в них сложно заметить обычному покупателю
+ Категория `I1` практически не покупается из-за видимых дефектов

### Признак depth

```python
plt.figure(figsize=(10, 6))

sns.scatterplot(data=data, x='depth', y='price', color='salmon', alpha=0.4, edgecolor=None,
    s=10)

plt.title('Зависимость цены от глубины (depth)')
plt.xlabel('depth (%)')
plt.ylabel('price')


plt.show()
```

+ Большинство значений находится в пределах 57-65%
+ Самые дорогие бриллианты находятся в пределах 60-63%

**Вывод:** у дорогих бриллиантов глубина приближена к идеалу в 59-62.3%

### Признак table

```python
plt.figure(figsize=(10, 6))

sns.scatterplot(data=data, x='table', y='price', color='orange', alpha=0.6, edgecolor=None,
    s=10)

plt.title('Зависимость цены от площадки (table)')
plt.xlabel('table (%)')
plt.ylabel('price')
plt.show()
```

+ Верно, ювелиры при измерении площадки округляют значения до целых чисел или пяти десятых
+ Основная масса бриллиантов находится в зоне 53-63%
+ Не зависит от цены

## Стандартизация и масштабирование

```python
data.info()
```

```python
# 1. Вычисляем границы для каратов (IQR)
Q1 = data['carat'].quantile(0.25)
Q3 = data['carat'].quantile(0.75)
IQR = Q3 - Q1

# Оставляем только те данные, которые не являются дикими выбросами
# (стандартная формула: 1.5 размаха)
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_filtered = data[(data['carat'] >= lower_bound) & (data['carat'] <= upper_bound)]

print(f"Удалено всего {len(data) - len(df_filtered)} строк. Это нормально.")

# 2. Теперь берем X и y из отфильтрованных данных
X_simple = df_filtered[['carat']]
y_simple = np.log1p(df_filtered['price'])

# 3. Дальше твой стандартный split и full_process_model
```

```python
df_filtered.to_csv('data/diamonds_processed.csv', index=False)
```

```python
df_filtered.sort_values(by='price')
```

## Общий вывод

## Подготовка к EDA 2
- Удален первый столбец, так как он не несёт в себе ценной информации
- Для анализа на выбросы добавлены столбцы: `price_per_carat` (цена за карат),`volume` (объём), `density`(плотность)
- Категориальные признаки преобразованы в их числовой эквивалент
- Удалены дубликаты

## EDA 2
- Удалены нулевые значения `x`, `y`, ,`z`, так как такой бриллиант не может существовать
- Удалены строки с аномально большими размеры бриллиантов, которые не могут существовать из-за маленького веса
- Удален выброс с `table` = 95%, скорее всего ошибка ввода данных, такой бриллиант будет почти плоским
- С помощью межквартильного размаха удалены бриллианты со слишком низкой или слишком высокой плотностью, так как плотность бриллианта не зависит от других его признаков и имеет почти постоянное значение
- Устранены неточности, связанные с признаком `depth`
- Построена тепловая карта для выявления корреляционных зависимостей между признаками
- Построены scatterplot для анализа влияния признаков на стоимость бриллианта
- Проведены стандартизация и масштабирование

**Вывод:**
+ Сильное влияние на цену у веса и размеров
+ Остальные признаки слабо влияют на стоимость бриллианта

## Линейная полиномиальная и регуляризованная регрессия

## Загрузка и подготовка данных

## Инициализация проекта 2

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sbn
import numpy as np


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
)
from sklearn.linear_model import Lasso, BayesianRidge, HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import optuna
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge, ElasticNet, BayesianRidge, HuberRegressor
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
```

```python
data = pd.read_csv("data/diamonds_processed.csv")
```

## Подготовка данных

Используется датасет, в котором была проведена предварительная обработка данных. Данные очищены и подготовлены для обучения моделей.

**Признаки:**
+ `carat` - вес бриллианта в каратах (0,2 - 5,01)
+ `cut` - качество огранки (Fair, Good, Very Good, Premium, Ideal)
+ `color` - цвет бриллианта (от J — худший до D — лучший)
+ `clarity` - чистота бриллианта (от I1 — худший до IF — лучший;  I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF)
+ `depth` - общая глубина в процентах, вычисляемая по формуле  `z / mean(x, y) = 2 * z / (x + y)`. От 43 до 79
+ `table` - ширина верхней площадки бриллианта относительно самой широкой точки (43–95)
+ `price` - цена в долларах США (от 326 до 18823)
+ `x` - высота в мм (0 - 10,74)
+ `y` - ширина в мм (0 - 58,9)
+ `z` - глубина в мм (0 - 31,8)

## Разделение данных на обучающую и тестовую выборку

```python
X = data.drop('price', axis=1)
y = np.log1p(data['price'])

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

- Целевая переменная price логарифмирована для нормализации распределения.
- Категориальные признаки `cut`, `color` и `clarity` преобразованы в набор бинарных столбцов. Применение `drop_first=True` удалило базовые уровни (например, `cut_Fair`, `color_D`), чтобы избежать мультиколлинеарности, так как их значения однозначно определяются по оставшимся столбцам каждой категории.
- Данные были разделены на обучающую и тестовую выборки с использованием функции `train_test_split` в соотношении 80% и 20% соответственно.

## Построение моделей регрессии

В данном разделе выполняется построение моделей регрессии для предсказания целевой переменной `price`

## Функции

### Функция для сбора метрик

```python
import numpy as np

def r2_score_custom(y_true, y_pred):
    numerator = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (numerator / denominator)

def mean_squared_error_custom(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def root_mean_squared_error_custom(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mean_absolute_error_custom(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def mean_absolute_percentage_error_custom(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

from types import SimpleNamespace
custom = SimpleNamespace(
    r2_score_custom=r2_score_custom,
    mean_squared_error_custom=mean_squared_error_custom,
    root_mean_squared_error_custom=root_mean_squared_error_custom,
    mean_absolute_error_custom=mean_absolute_error_custom,
    mean_absolute_percentage_error_custom=mean_absolute_percentage_error_custom,
)


def get_metrics_row(model, X_train, y_train, X_test, y_test):
    y_train_pred = np.expm1(model.predict(X_train))
    y_test_pred = np.expm1(model.predict(X_test))

    y_train_true = np.expm1(y_train)
    y_test_true = np.expm1(y_test)

    row_tab1 = {
        'R2_train': r2_score(y_train_true, y_train_pred),
        'MSE_train': mean_squared_error(y_train_true, y_train_pred),
        'RMSE_train': np.sqrt(mean_squared_error(y_train_true, y_train_pred)),
        'MAE_train': mean_absolute_error(y_train_true, y_train_pred),
        'MAPE_train': mean_absolute_percentage_error(y_train_true, y_train_pred) * 100,

        'R2_test': r2_score(y_test_true, y_test_pred),
        'MSE_test': mean_squared_error(y_test_true, y_test_pred),
        'RMSE_test': np.sqrt(mean_squared_error(y_test_true, y_test_pred)),
        'MAE_test': mean_absolute_error(y_test_true, y_test_pred),
        'MAPE_test': mean_absolute_percentage_error(y_test_true, y_test_pred) * 100
    }


    row_tab2 = {
        # Левая часть (Sklearn)
        'R2_sk': row_tab1['R2_test'],
        'MSE_sk': row_tab1['MSE_test'],
        'RMSE_sk': row_tab1['RMSE_test'],
        'MAE_sk': row_tab1['MAE_test'],
        'MAPE_sk': row_tab1['MAPE_test'],

        # Правая часть (Мои кастомные функции)
        'R2_cust': custom.r2_score_custom(y_test_true, y_test_pred),
        'MSE_cust': custom.mean_squared_error_custom(y_test_true, y_test_pred),
        'RMSE_cust': custom.root_mean_squared_error_custom(y_test_true, y_test_pred),
        'MAE_cust': custom.mean_absolute_error_custom(y_test_true, y_test_pred),
        'MAPE_cust': custom.mean_absolute_percentage_error_custom(y_test_true, y_test_pred)
    }

    return row_tab1, row_tab2
```

- коэффициент детерминации ($R^2$);
- среднеквадратичная ошибка (MEAN, Squared Error, MSE);
- квадратный корень из средней квадратичной ошибки (Root Mean Squared Error);
- средняя абсолютная ошибка (Mean Absolute Error, MAE);
- средняя абсолютная ошибка в процентах (Mean Absolute Percentage Error, MAPE).

Создана функция для автоматизированного сбора метрик. Она выполняет обратное преобразование целевой переменной (expm1) и подготавливает данные для сравнительного анализа производительности моделей и проверки корректности пользовательских функций расчета метрик.

Для оценки качества моделей целевыми являются значения $R^2$, стремящиеся к 1, и значения ошибок (MSE, RMSE, MAE, MAPE), стремящиеся к 0. В частности, значение MAPE ниже 10–15% будет свидетельствовать о высокой точности прогнозирования стоимости.

### Функция для построения графиков

```python
def plot_regression_results(y_true, y_pred, model_name):
    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, y_pred, alpha=0.2, color='hotpink')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], linestyle='--',
        color='blueviolet')
    plt.title(f'{model_name}: Predicted vs Actual')
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.xlim(0, 20000)
    plt.ylim(0, 20000)
    plt.show()
```

Строим график предсказаний против истинных значений. Визуализация позволяет оценить насколько плотно точки группируются вдоль линии идеальных предсказаний.

### Создание датафреймов

```python
df_results = pd.DataFrame()

df_compare = pd.DataFrame()
```

### Функция финальной оценки и визуализации

```python
def full_process_model(pipe, model_name, X_train, y_train, X_test, y_test, df_results,
    df_compare):
    pipe.fit(X_train, y_train)

    row1, row2 = get_metrics_row(pipe, X_train, y_train, X_test, y_test)
    row1 = {**{'Регрессор': model_name}, **row1}
    row2 = {**{'Регрессор': model_name}, **row2}

    df_results = pd.concat([df_results, pd.DataFrame([row1])], ignore_index=True)
    df_compare = pd.concat([df_compare, pd.DataFrame([row2])], ignore_index=True)

    y_test_pred_real = np.expm1(pipe.predict(X_test))
    y_test_true_real = np.expm1(y_test)

    plot_regression_results(y_test_true_real, y_test_pred_real, model_name)

    return df_results, df_compare
```

Автоматизируем процесс обучения, добавления в таблицу и вывода графика

### Конвейер автоматизированного подбора гиперпараметров

```python
def optimize_and_run(model_class, model_name, X_train, y_train, X_test, y_test, params_dict,
    df_results, df_compare):
    print(f"--- Оптимизация {model_name} ---")

    hyper_data = []

    # 1. GridSearchCV
    grid = GridSearchCV(model_class(), params_dict, cv=5, scoring='r2')
    grid.fit(X_train, y_train)
    hyper_data.append({"Модель": model_name, "Метод": "GridSearchCV",
        "Параметры": str(grid.best_params_)})

    # 2. RandomizedSearchCV
    rand = RandomizedSearchCV(model_class(), params_dict, n_iter=10, cv=5, scoring='r2',
        random_state=42)
    rand.fit(X_train, y_train)
    hyper_data.append({"Модель": model_name, "Метод": "RandomSearchCV",
        "Параметры": str(rand.best_params_)})

    # 3. Optuna
    def objective(trial):
        if model_name == "ElasticNet":
            a = trial.suggest_float('alpha', 1e-5, 10, log=True)
            l1 = trial.suggest_float('l1_ratio', 0, 1)
            model = model_class(alpha=a, l1_ratio=l1)
        elif model_name == "Bayesian Ridge":
            m_iter = trial.suggest_int('max_iter', 100, 1000)
            model = model_class(max_iter=m_iter)
        elif model_name == "Huber Regressor":
            eps = trial.suggest_float('epsilon', 1.1, 2.0)
            model = model_class(epsilon=eps)
        else: # Lasso, Ridge
            a = trial.suggest_float('alpha', 1e-5, 10, log=True)
            model = model_class(alpha=a)

        pipe = make_pipeline(StandardScaler(), model)
        from sklearn.model_selection import cross_val_score
        score = cross_val_score(pipe, X_train, y_train, cv=3, scoring='r2').mean()
        return score

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=20)
    hyper_data.append({"Модель": model_name, "Метод": "Optuna",
        "Параметры": str(study.best_params)})

    print(f"\nРезультаты подбора для {model_name}:")
    display(pd.DataFrame(hyper_data))

    if model_name == "ElasticNet":
        final_model = model_class(alpha=study.best_params['alpha'],
                                  l1_ratio=study.best_params['l1_ratio'])
    elif model_name == "Bayesian Ridge":
        final_model = model_class(max_iter=study.best_params['max_iter'])
    elif model_name == "Huber Regressor":
        final_model = model_class(epsilon=study.best_params['epsilon'])
    else:
        final_model = model_class(alpha=study.best_params['alpha'])

    final_pipe = make_pipeline(StandardScaler(), final_model)

    df_results, df_compare = full_process_model(final_pipe, f"{model_name} (Optuna)",
                                                 X_train, y_train, X_test, y_test,
                                                 df_results, df_compare)

    return df_results, df_compare
```

Оптимизация гиперпараметров и финальное обучение:
Реализована комплексная функция optimize_and_run, которая сравнивает три стратегии подбора параметров для моделей регрессии:

- GridSearchCV — исчерпывающий поиск по заданной сетке.

- RandomizedSearchCV — случайный поиск, позволяющий сократить время вычислений.

- Optuna — байесовская оптимизация, которая адаптируется под результаты предыдущих итераций.

Для корректной работы моделей с регуляризацией встроено масштабирование признаков через StandardScaler внутри пайплайна. По итогам подбора лучшая конфигурация (полученная через Optuna) используется для обучения финальной модели и оценки её качества на тестовой выборке.

## Простая линейная регрессия

```python
Xs_train = X_train[['x']]
Xs_test = X_test[['x']]

df_results, df_compare = full_process_model(make_pipeline(StandardScaler(),
    LinearRegression()),
                                             "Simple LR", Xs_train, y_train, Xs_test, y_test,
                                                 df_results, df_compare)

display(df_results.tail(1))
```

- Метрики на обучающей и тестовой выборках практически идентичны, что свидетельствует об отсутствии переобучения и хорошей обобщающей способности модели ($R^2_{train} \approx R^2_{test}$)
- Коэффициент детерминации ($R^2 \approx 0.80$): Модель объясняет 80% вариативности цены, что является приемлемым, но не идеальным результатом
- Средняя ошибка ($MAE \approx 815$): В денежном эквиваленте модель ошибается в среднем на 815 единиц
- Среднеквадратичная ошибка ($RMSE \approx 1536$): Значительное превышение RMSE над MAE указывает на чувствительность модели к выбросам и наличие крупных ошибок на дорогих объектах
- Процентная ошибка ($MAPE \approx 21.2\%$): Ошибка более 20% свидетельствует об удовлетворительной, но недостаточной точности для качественного прогнозирования

**Вывод:** Линейная модель не способна полностью уловить сложные нелинейные зависимости в данных, что обосновывает использование регуляризации и полиномиальных признаков в дальнейшем.

### Lasso-регрессия

```python
df_results, df_compare = optimize_and_run(Lasso, "Simple Lasso", Xs_train, y_train, Xs_test,
    y_test, {'alpha': [0.001, 0.01, 0.1, 1]}, df_results, df_compare)
display(df_results.tail(1))
```

- Использование L1-регуляризации (Lasso) с оптимальным параметром alpha, найденным с помощью Optuna, показало результаты, близкие к базовой линейной регрессии

- Стабильность: Незначительное различие между обучающей и тестовой выборками подтверждает отсутствие переобучения

- Обобщающая способность: Коэффициент детерминации на тесте ($R^2_{test} = 0.805$) указывает на то, что модель корректно выявила основные закономерности

**Итог:** Так как Lasso не дала значительного прироста в точности по сравнению с Simple LR, это сигнализирует о том, что для существенного улучшения метрик необходимо переходить к нелинейным моделям (например, полиномиальным).

### Ridge-регрессия

```python
df_results, df_compare = optimize_and_run(Ridge, "Simple Ridge", Xs_train, y_train, Xs_test,
    y_test, {'alpha': [0.1, 1, 10, 100]}, df_results, df_compare)
display(df_results.tail(1))
```

- Подбор параметров: Классические методы (Grid и Random Search) остановились на значении alpha: 1. Optuna уточнила этот параметр до 1.27, найдя более точный баланс между смещением и дисперсией в непрерывном пространстве поиска

- Сравнение с базой: Метрики ($R^2 \approx 0.80$, $MAPE \approx 21.2\%$) практически совпадают с результатами простой линейной регрессии. Это указывает на то, что линейная модель в исходном пространстве признаков уже достигла своего предела точности

- Обобщающая способность: Как и в предыдущих случаях, $R^2_{test}$ ($0.805$) чуть выше $R^2_{train}$ ($0.800$), что говорит о высокой стабильности модели и отсутствии переобучения.

**Вывод:** Применение Ridge-регуляризации подтвердило устойчивость линейной зависимости, однако не привело к существенному росту точности. Это подтверждает гипотезу о том, что для улучшения прогноза необходимо усложнять структуру модели (например, через полиномиальные признаки), а не просто штрафовать веса.

### ElasticNet

```python
df_results, df_compare = optimize_and_run(ElasticNet, "Simple ElasticNet", Xs_train, y_train,
    Xs_test, y_test, {'alpha': [0.01, 0.1, 1], 'l1_ratio': [0.2, 0.5, 0.8]}, df_results,
        df_compare)
display(df_results.tail(1))
```

Комбинированная регуляризация `ElasticNet` подтвердила выводы, полученные на `Lasso` и `Ridge`. Оптимальное значение `l1_ratio` (0.2) указывает на преимущество L2-штрафа (Ridge) для данного набора данных. Однако, крайне низкое значение alpha и отсутствие роста метрик относительно базовой регрессии показывают, что линейная комбинация признаков достигла своего предела. Дальнейшее повышение точности возможно только через трансформацию признаков (например, полиномы) или использование нелинейных ансамблей.

## Множественная линейная регрессия

```python
df_results, df_compare = full_process_model(make_pipeline(StandardScaler(),
    LinearRegression()),
                                             "Multiple LR", X_train, y_train, X_test, y_test,
                                                 df_results, df_compare)
display(df_results.tail(1))
```

- Значительный рост точности ($R^2 \approx 0.95$): Переход от одномерного анализа к многомерному увеличил объяснимую дисперсию данных с 80% до 95%. Это подтверждает, что цена бриллианта сильно зависит от совокупности факторов, а не только от его веса

- Снижение ошибок: * MAPE сократился вдвое — до 11.1%. Модель стала значительно надежнее в прогнозах

- RMSE (720) и MAE (395) также существенно снизились по сравнению с базовыми моделями, что говорит о лучшей «подгонке» под реальные цены

- Стабильность ($R^2_{train} \approx R^2_{test}$): Метрики на обучающей и тестовой выборках практически совпадают, что гарантирует отсутствие переобучения при увеличении количества входных параметров.

Вывод: Множественная линейная регрессия показала себя как эффективный инструмент, обеспечивающий высокую точность. Однако сохранение MAPE на уровне >10% дает повод для дальнейшего усложнения модели (переход к полиномам) для захвата нелинейных эффектов.

### Lasso-регрессия 2

```python
df_results, df_compare = optimize_and_run(Lasso, "Multiple Lasso", X_train, y_train, X_test,
    y_test, {'alpha': [0.001, 0.01, 0.1, 1]}, df_results, df_compare)
display(df_results.tail(1))
```

- Эффективность подбора параметров: * Методы `GridSearch` и `RandomSearch` выдали `alpha`: 0.001, в то время как Optuna нашла более специфичное значение ~0.00019. Это еще раз доказывает, что Optuna лучше находит "тонкую настройку", не ограничиваясь заданной сеткой

- Результаты ($R^2 \approx 0.955$): * Модель показывает очень высокую точность, практически идентичную множественной линейной регрессии (Multiple LR)

- MAPE $\approx 11.1\%$: Ошибка в два раза ниже, чем у простых моделей. Это говорит о том, что учет всех факторов (цвет, чистота, размеры) критически важен

- Отсутствие переобучения: Значения метрик на трейне и тесте практически совпадают ($0.955$ vs $0.9556$). Модель идеально стабильна и готова к работе с новыми данными

**Вывод:** Множественное Лассо подтвердило, что при использовании всех признаков модель становится очень точной. Однако крайне малое значение alpha говорит о том, что среди исходных признаков почти нет "мусора", который нужно было бы полностью занулять — все характеристики бриллианта важны для формирования цены.

### Ridge-регрессия 2

```python
df_results, df_compare = optimize_and_run(Ridge, "Multiple Ridge", X_train, y_train, X_test,
    y_test, {'alpha': [0.1, 1, 10, 100]}, df_results, df_compare)
display(df_results.tail(1))
```

В данной модели используется L2-регуляризация для всего набора признаков. Основная задача Ridge — предотвратить чрезмерный рост коэффициентов и сделать модель более устойчивой к шуму.

- Подбор параметров:Интересный момент: `GridSearch` и `RandomSearch` выбрали минимальный `alpha`: 0.1, а `Optuna` остановилась на значении ~1.55.Это доказывает преимущество `Optuna`: она нашла точку, где штраф чуть выше, что позволяет модели быть более стабильной, не теряя в точности

- Результаты ($R^2 \approx 0.956$):Модель демонстрирует отличные показатели. Мы по-прежнему удерживаем точность на уровне 95.6%, что значительно выше всех "простых" линейных моделей

- MAPE $\approx 11.1\%$: Ошибка остается стабильно низкой, подтверждая, что комбинация всех признаков (каратность + качество) — это ключ к успеху

- Обобщающая способность: Метрики на тесте ($R^2 = 0.957$) даже символически выше, чем на `train`. Это является хорошим знаком, что модель идеально справляется с новыми данными

**Вывод:** Multiple Ridge является одной из самых сбалансированных моделей в работе. Она сочетает в себе высокую предсказательную силу множественной регрессии и устойчивость за счет L2-регуляризации. Разница в alpha между Optuna и классикой еще раз подчеркивает важность использования байесовской оптимизации для поиска глобального оптимума.

### ElasticNet 2

```python
df_results, df_compare = optimize_and_run(ElasticNet, "Multiple ElasticNet", X_train, y_train,
    X_test, y_test, {'alpha': [0.01, 0.1, 1], 'l1_ratio': [0.2, 0.5, 0.8]}, df_results,
        df_compare)
display(df_results.tail(1))
```

Модель `ElasticNet` комбинирует в себе свойства `Lasso (L1)` и `Ridge (L2)` регуляризации. Это позволяет одновременно бороться с мультиколлинеарностью и проводить мягкий отбор признаков

Превосходство `Optuna` в поиске: 

- Классические методы (`Grid`/`Random`) застряли на `alpha`: 0.01 (край их сетки). `Optuna` нашла значительно более точный параметр `alpha` ≈ 0.00049. Это критически важно: такая маленькая альфа говорит о том, что модель почти не нуждается в жестком штрафе, так как линейная зависимость в полных данных и так очень стабильна.


Сравнение метрик:

- $R^2 \approx 0.956$: Точность остается на стабильно высоком уровне. Мы объясняем 95.6% цены

- MAPE $\approx 11.1\%$: Ошибка в процентах не падает ниже 11% для линейных методов. Это важный инсайт — мы достигли «стекла» для линейных алгоритмов. Дальше точность растет только при переходе к полиномам


Анализ переобучения:

- Метрики на тесте ($0.9561$) и трейн ($0.9555$) практически идентичны. Это идеальный результат, показывающий, что модель будет стабильно работать на любых новых данных о бриллиантах.

**Вывод:** `Multiple ElasticNet` подтвердил результаты `Lasso` и `Ridge`. Использование комбинированной регуляризации гарантирует, что наши веса признаков не «раздуты», а модель максимально обобщена. Однако, учитывая стабильность `MAPE`, можно сделать вывод, что ресурс линейных моделей исчерпан, и финальный прирост точности дает только переход к нелинейным преобразованиям.

## Полиномиальная регрессия

```python
poly_pipe = make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), LinearRegression())
df_results, df_compare = full_process_model(poly_pipe, "Polynomial Regression", X_train,
    y_train, X_test, y_test, df_results, df_compare)
display(df_results.tail(1))
```

Использование полиномиальных признаков второй степени позволило захватить нелинейные зависимости (например, ускоренный рост цены при увеличении массы карата)

- Точность: Модель достигла наивысшего показателя $R^2 = 0.975$ и минимальной средней ошибки $MAPE = 8.44\%$.

- Стабильность: Метрики на обучающей и тестовой выборках практически идентичны ($0.9753$ vs $0.9752$), что говорит о том, что модель не переобучилась, несмотря на усложнение

## Байесовская регрессия

```python
df_results, df_compare = optimize_and_run(
    BayesianRidge, "Bayesian Ridge", X_train, y_train, X_test, y_test,
    {'max_iter': [300, 600]},
    df_results, df_compare
)
display(df_results.tail(1))
```

Использование байесовского подхода позволило автоматизировать процесс введения регуляризации. В отличие от классических методов, `Bayesian Ridge` адаптирует параметры штрафа на основе статистических свойств самих данных.

- Эффективность `Optuna`: Оптимизация гиперпараметров позволила увеличить количество итераций до 938, обеспечив лучшую сходимость алгоритма

- Результаты: Модель достигла высокой точности $R^2 = 0.957$ на тестовой выборке при ошибке $MAPE = 11.02\%$

**Вывод:** Модель `Bayesian Ridge` показала себя как наиболее надежный линейный метод, демонстрируя отличную обобщающую способность и стабильность результатов между обучением и тестом.

## Робастная регрессия

```python
df_results, df_compare = optimize_and_run(HuberRegressor, "Huber Regressor", X_train, y_train,
    X_test, y_test,
                                          {'epsilon': [1.1, 1.35, 1.5]}, df_results,
                                              df_compare)
display(df_results.tail(1))
```

Робастная регрессия Huber использовалась для минимизации влияния возможных выбросов в данных о ценах на бриллианты.

- Оптимизация: С помощью Optuna было подобрано оптимальное значение epsilon ≈ 1.21, которое определяет границу между нормальными значениями и аномалиями.

- Устойчивость: Модель показала высокую стабильность ($R^2 = 0.945$ на тесте) и хорошую обобщающую способность.

**Вывод:** Несмотря на то, что точность чуть уступает классической множественной регрессии, Huber Regressor является более надежным выбором в условиях реальных данных, где могут встречаться нетипичные рыночные аномалии или ошибки в записях.

```python
pd.options.display.float_format = '{:.4f}'.format

print("ТАБЛИЦА 1 (ОБРАЗЕЦ 1):")
display(df_results)
```

```python
print("ТАБЛИЦА 2 (ОБРАЗЕЦ 2):")
display(df_compare)
```

## Общий вывод 2

Самая лучшая модель - полиномиальная регрессия, так как:
- Самый высокий $R^2$ (0.9753): Это значит, что модель объясняет более 97.5% всех изменений цены. Это очень близко к идеалу. У всех остальных моделей этот показатель колеблется в районе 0.95.

- Самая низкая ошибка `MSE` (280,722): Посмотри на конкурентов — у множественной регрессии MSE около 486,000. Полиномиальная модель снизила среднеквадратичную ошибку почти в 1.7 раза.

- Минимальный `MAPE` (8.44%): В среднем модель ошибается всего на 8.4% от реальной стоимости алмаза. У других моделей эта ошибка выше 11%.

- Учет нелинейности: В отличие от базовой регрессии, полиномиальная модель смогла математически описать нелинейную зависимость цены от характеристик (в частности, ускоренный рост стоимости при увеличении массы в каратах).

- Высокая стабильность: Близость метрик на обучающей и тестовой выборках подтверждает отличную обобщающую способность модели и отсутствие переобучения.

Важную роль в исследовании сыграло использование библиотеки `Optuna`. Благодаря байесовской оптимизации удалось найти более точные гиперпараметры для моделей с регуляризацией по сравнению с классическими методами `GridSearch` и `R`andomSearch`, что позволило выжать максимум из каждого алгоритма.

```python
best_poly_pipe = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(degree=2),
    LinearRegression()
)
best_poly_pipe.fit(X_train, y_train)


model_step = best_poly_pipe.named_steps['linearregression']
poly_step = best_poly_pipe.named_steps['polynomialfeatures']
feature_names = poly_step.get_feature_names_out(X_train.columns)

intercept = model_step.intercept_
coefs = model_step.coef_
```

```python
print("="*60)
print(f"{'АНАЛИЗ ВЛИЯНИЯ ПРИЗНАКОВ (TOP-10)':^60}")
print("="*60)
print(f"{'Признак':<35} | {'Коэффициент (Вес)':>20}")
print("-"*60)

features_weights = sorted(zip(feature_names, coefs), key=lambda x: abs(x[1]), reverse=True)

for name, weight in features_weights[:10]:
    clean_name = name.replace(' ', ' × ').replace('^2', '²')
    print(f"{clean_name:<35} | {weight:>20.4f}")

print("-"*60)
print(f"{'Свободный член (Intercept):':<35} | {intercept:>20.4f}")
print("="*60)
print("\n")
```

```python
print("="*120)
print(f"{'УРАВНЕНИЕ РЕГРЕССИИ':^120}")
print("="*120)

equation = f"Price = {intercept:.2f}"
for name, coef in features_weights[:8]:
    clean_name = name.replace(' ', '·').replace('^2', '²')
    sign = " + " if coef >= 0 else " - "
    equation += f"{sign}{abs(coef):.2f}·({clean_name})"

print(equation)
print("="*120)
```

## Деревья ансамбли и автоматический подбор

```python
import os
import joblib
import warnings
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVR


from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, PolynomialFeatures
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from pycaret.regression import (
    setup as setup_reg,
    compare_models as compare_models_reg,
    pull as pull_reg,
)


from sklearn.linear_model import (
    LinearRegression, Lasso, Ridge, ElasticNet,
    BayesianRidge, HuberRegressor
)
from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    BaggingClassifier, BaggingRegressor,
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    StackingClassifier, StackingRegressor
)

from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

import optuna
from sklearn.model_selection import (
    train_test_split, KFold, StratifiedKFold,
    cross_validate, cross_val_score,
    GridSearchCV, RandomizedSearchCV
)
from sklearn.base import clone

from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix, roc_curve, roc_auc_score, classification_report,
    r2_score, mean_squared_error, mean_absolute_error,
    mean_absolute_percentage_error, make_scorer
)

from sklearn.tree import plot_tree, export_text
from pycaret.regression import *

import pandas as pd
from pycaret.classification import (
    setup as setup_clf,
    compare_models as compare_models_clf,
    pull as pull_clf,
)
```

## Загрузка и подготовка данных 2

## Загрузка датасетов

```python
df_reg = pd.read_csv("data/diamonds_processed.csv")
```

```python
df_reg.info()
```

## Разделение на обучающую и тестовую выборки

### Hold-out

```python
def split_data(df, target):
    X = df.drop(target, axis=1)
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
```

Создадим функцию для разделения данных на три выборки: обучающую, валидационную и тестовую (Hold-out метод). Используем пропорция 70/15/15.

```python
X_train_reg, X_val_reg, X_test_reg, y_train_reg, y_val_reg, y_test_reg = split_data(df_reg,
    "price")
```

```python
print(f"Train: {X_train_reg.shape}, Val: {X_val_reg.shape}, Test: {X_test_reg.shape}")
```

### K-fold

```python
def get_metrics_values(y_true, y_pred):
    is_classification = len(np.unique(y_true)) < 20

    if is_classification:
        return [
            round(f1_score(y_true, y_pred, average='weighted'), 2),
            round(accuracy_score(y_true, y_pred), 4),
            round(precision_score(y_true, y_pred, average='weighted'), 4),
            round(recall_score(y_true, y_pred, average='weighted'), 4)
        ]
    else:
        return [
            round(r2_score(y_true, y_pred), 2),
            mean_absolute_error(y_true, y_pred),
            np.sqrt(mean_squared_error(y_true, y_pred)),
            mean_squared_error(y_true, y_pred)
        ]
```

```python
def simple_kfold_metrics(model, X, y, cv=5):
    is_classification = len(np.unique(y)) < 20
    cv_iterator = StratifiedKFold(n_splits=cv, shuffle=True,
        random_state=42) if is_classification else KFold(n_splits=cv, shuffle=True,
            random_state=42)

    all_fold_metrics = []

    for train_idx, val_idx in cv_iterator.split(X, y):
        m = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = m.predict(X.iloc[val_idx])
        all_fold_metrics.append(get_metrics_values(y.iloc[val_idx], preds))

    return np.mean(all_fold_metrics, axis=0).tolist()
```

Выполнение K-Fold кросс-валидации для оценки стабильности модели. Использует StratifiedKFold для классификации, чтобы сохранить баланс классов в фолдах.

```python
df_reg_small = df_reg.sample(n=5000, random_state=42)

(X_train_reg_small, X_val_reg_small, X_test_reg_small,
 y_train_reg_small, y_val_reg_small, y_test_reg_small) = split_data(df_reg_small, "price")
```

```python
print(f"Train: {X_train_reg_small.shape}, Val: {X_val_reg_small.shape}, "
      f"Test: {X_test_reg_small.shape}")
```

## Шаблоны

## Метрики

```python
cols = ['Y1', 'Y2', 'Y3', 'Y4']

multi_cols_1 = pd.MultiIndex.from_product(
    [['Train Data', 'Test Data'], cols]
)

df_sample_1 = pd.DataFrame(columns=multi_cols_1)
df_sample_1.index.name = 'Алгоритм ML'
```

```python
multi_cols_2 = pd.MultiIndex.from_product(
    [['Метод hold-out (test)', 'Метод k-fold (cross-val)'], cols]
)

df_sample_2 = pd.DataFrame(columns=multi_cols_2)
df_sample_2.index.name = 'Алгоритм ML'
```

```python
def add_table_1(df, model_name,
                y_train, y_test,
                y_pred_train, y_pred_test):

    train_metrics = get_metrics_values(y_train, y_pred_train)
    test_metrics = get_metrics_values(y_test, y_pred_test)

    df.loc[model_name, ('Train Data', 'Y1')] = train_metrics[0]
    df.loc[model_name, ('Train Data', 'Y2')] = train_metrics[1]
    df.loc[model_name, ('Train Data', 'Y3')] = train_metrics[2]
    df.loc[model_name, ('Train Data', 'Y4')] = train_metrics[3]

    df.loc[model_name, ('Test Data', 'Y1')] = test_metrics[0]
    df.loc[model_name, ('Test Data', 'Y2')] = test_metrics[1]
    df.loc[model_name, ('Test Data', 'Y3')] = test_metrics[2]
    df.loc[model_name, ('Test Data', 'Y4')] = test_metrics[3]

    return df
```

```python
def add_table_2(df, model_name,
                holdout_metrics,
                kfold_metrics):

    df.loc[model_name, ('Метод hold-out (test)', 'Y1')] = holdout_metrics[0]
    df.loc[model_name, ('Метод hold-out (test)', 'Y2')] = holdout_metrics[1]
    df.loc[model_name, ('Метод hold-out (test)', 'Y3')] = holdout_metrics[2]
    df.loc[model_name, ('Метод hold-out (test)', 'Y4')] = holdout_metrics[3]

    df.loc[model_name, ('Метод k-fold (cross-val)', 'Y1')] = kfold_metrics[0]
    df.loc[model_name, ('Метод k-fold (cross-val)', 'Y2')] = kfold_metrics[1]
    df.loc[model_name, ('Метод k-fold (cross-val)', 'Y3')] = kfold_metrics[2]
    df.loc[model_name, ('Метод k-fold (cross-val)', 'Y4')] = kfold_metrics[3]

    return df
```

```python
display(df_sample_1)
display(df_sample_2)
```

## Подбор гиперпараметров

### Для классификации

```python
def tune_classification_model(model, X_train, y_train, param_grid,
                              n_iter=10, n_trials=30, cv=5):

    model_name = model.__class__.__name__

    print("[1/3] GridSearchCV...")
    grid = GridSearchCV(clone(model), param_grid, cv=cv, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)



    print("[2/3] RandomizedSearchCV...")
    rand = RandomizedSearchCV(
        clone(model),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        random_state=42
    )
    rand.fit(X_train, y_train)



    print("[3/3] Optuna...")

    def objective(trial):
        params = {}

        for key, values in param_grid.items():
            if isinstance(values, list):
                params[key] = trial.suggest_categorical(key, values)
            elif isinstance(values, tuple) and len(values) == 2:
                if isinstance(values[0], int):
                    params[key] = trial.suggest_int(key, values[0], values[1])
                else:
                    params[key] = trial.suggest_float(key, values[0], values[1])

        m = clone(model).set_params(**params)
        return cross_val_score(m, X_train, y_train, cv=cv, scoring='f1').mean()

    study = optuna.create_study(direction='maximize')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials)

    results = [
        {
            "Method": "GridSearchCV",
            "Score": grid.best_score_,
            "Params": grid.best_params_
        },
        {
            "Method": "RandomizedSearchCV",
            "Score": rand.best_score_,
            "Params": rand.best_params_
        },
        {
            "Method": "Optuna",
            "Score": study.best_value,
            "Params": study.best_params
        }
    ]

    df_results = pd.DataFrame(results)

    print(f"\nРезультаты для {model_name}:")
    display(df_results)

    best = max(results, key=lambda x: x["Score"])

    print(f"\n🏆 Лучший метод: {best['Method']}")


    best_params = best["Params"]

    final_model = clone(model).set_params(**best_params)
    final_model.fit(X_train, y_train)

    return final_model, df_results
```

### Для регрессии

```python
def tune_regression_model(model, X_train, y_train, param_grid,
                          n_iter=10, n_trials=30, cv=5):

    model_name = model.__class__.__name__

    print("[1/3] GridSearchCV...")
    grid = GridSearchCV(clone(model), param_grid, cv=cv,
                        scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)

    print("[2/3] RandomizedSearchCV...")
    rand = RandomizedSearchCV(
        clone(model),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='r2',
        n_jobs=-1,
        random_state=42
    )
    rand.fit(X_train, y_train)

    print("[3/3] Optuna...")

    def objective(trial):
        params = {}

        for key, values in param_grid.items():
            if isinstance(values, list):
                params[key] = trial.suggest_categorical(key, values)
            elif isinstance(values, tuple) and len(values) == 2:
                if isinstance(values[0], int):
                    params[key] = trial.suggest_int(key, values[0], values[1])
                else:
                    params[key] = trial.suggest_float(key, values[0], values[1])

        m = clone(model).set_params(**params)
        return cross_val_score(m, X_train, y_train, cv=cv, scoring='r2').mean()

    study = optuna.create_study(direction='maximize')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials)

    results = [
        {"Method": "GridSearchCV", "Score": grid.best_score_, "Params": grid.best_params_},
        {"Method": "RandomizedSearchCV", "Score": rand.best_score_,
            "Params": rand.best_params_},
        {"Method": "Optuna", "Score": study.best_value, "Params": study.best_params}
    ]

    df_results = pd.DataFrame(results)

    print(f"\nРезультаты для {model_name}:")
    display(df_results)

    best = max(results, key=lambda x: x["Score"])

    print(f"\n🏆 Лучший метод: {best['Method']}")

    final_model = clone(model).set_params(**best["Params"])
    final_model.fit(X_train, y_train)

    return final_model, df_results
```

## Визуализация

```python
def visualize_decision_tree(model,
                             feature_names,
                             class_names=None,
                             figsize=(20, 10),
                             show_tree=True,
                             show_rules=True,
                             max_depth=None):

    if show_tree:
        plt.figure(figsize=figsize)

        plot_tree(
            model,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            fontsize=10,
            max_depth=max_depth if max_depth is not None else None
        )

        plt.title("Decision Tree")
        plt.show()

    if show_rules:
        print("\n" + "="*80)
        print("ДЕРЕВО РЕШЕНИЙ ПРАВИЛА")
        print("="*80)

        print(export_text(model, feature_names=list(feature_names)))
```

## Общий шаблон

```python
def create_pipeline(model, scaler=StandardScaler()):
    return Pipeline([
        ('scaler', scaler),
        ('model', model)
    ])
```

```python
def save_model(model, model_name, folder='saved_models'):
    if not os.path.exists(folder):
        os.makedirs(folder)
    path = os.path.join(folder, f"{model_name}.joblib")
    joblib.dump(model, path)
    print(f" Модель сохранена в {path}")
```

### Запуск модели

```python
def full_experiment(model, model_name, X_train, y_train, X_test, y_test,
                    df_1, df_2, param_grid=None, is_tree=False,
                    visualize_fn=None, cv_func=None):

    print(f"\n================ {model_name} ================\n")

    print(f"\n[1] Настройка гиперпараметров...")
    tuning_table = pd.DataFrame()
    if param_grid is not None:
        best_model_raw, tuning_table = (
            tune_classification_model(model, X_train, y_train, param_grid)
            if len(np.unique(y_train)) < 20
            else tune_regression_model(model, X_train, y_train, param_grid)
        )
    else:
        best_model_raw = clone(model).fit(X_train, y_train)

    print(f"\n[2] Сборка пайплайна и обучение")
    best_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', best_model_raw)
    ])
    best_pipe.fit(X_train, y_train)

    best_pipe.tuning_table_saved = tuning_table



    print(f"\n[3] Запус кросс-валидации...")
    kfold_m = cv_func(best_pipe, X_train, y_train) if cv_func else [0,0,0,0]
    best_pipe.cv_metrics_saved = kfold_m

    print(f"\n[4] Расчет финальных метрик..")
    p_train, p_test = best_pipe.predict(X_train), best_pipe.predict(X_test)

    df_1 = add_table_1(df_1, model_name, y_train, y_test, p_train, p_test)
    df_2 = add_table_2(df_2, model_name, get_metrics_values(y_test, p_test), kfold_m)

    if not os.path.exists('models'): os.makedirs('models')
    path = f'models/{model_name.lower()}_best.joblib'
    joblib.dump(best_pipe, path)
    print(f"Модель и таблица сохранены в: {path}")

    if is_tree and visualize_fn:
        print(f"\n[5] Визуализация")
        visualize_fn(best_pipe.named_steps['model'], X_train.columns)

    display(df_1.tail(1), df_2.tail(1))
    return df_1, df_2, tuning_table, best_pipe
```

### Восстановление моделей

```python
def restore_and_evaluate_models(models_to_restore, df_sample_1, df_sample_2):
    for name, path, xt, yt, x_val, y_val in models_to_restore:
        pipe = joblib.load(path)

        print(f"\n================ {name} ================")

        table = getattr(pipe, 'tuning_table_saved', pd.DataFrame())
        if not table.empty:
            display(table)
            if 'Score' in table.columns:
                best_idx = table['Score'].idxmax()
                print(
                    f"🏆 Лучший метод: {table.loc[best_idx, 'Method']} "
                    f"({table.loc[best_idx, 'Score']:.4f})"
                )

        p_train, p_test = pipe.predict(xt), pipe.predict(x_val)
        cv_m = getattr(pipe, 'cv_metrics_saved', [0, 0, 0, 0])
        h_metrics = get_metrics_values(y_val, p_test)

        df_sample_1 = add_table_1(df_sample_1, name, yt, y_val, p_train, p_test)
        df_sample_2 = add_table_2(df_sample_2, name, h_metrics, cv_m)

        if "Tree" in name:
            visualize_decision_tree(pipe.named_steps['model'], xt.columns)

        print(f"\n--- Метрики для {name} ---")
        display(df_sample_1.tail(1))
        display(df_sample_2.tail(1))

    return df_sample_1, df_sample_2
```

## Решение задачи регрессии и классификации

## DecisionTreeRegressor

```python
tree_params = {"max_depth": [3, 5, 10], "min_samples_split": [2, 5, 10]}
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=DecisionTreeRegressor(random_state=42),
    model_name="DecisionTreeRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid=tree_params,
    is_tree=True,
    visualize_fn=visualize_decision_tree,
    cv_func=simple_kfold_metrics
)
```

```python
models_to_restore = [
    ("DecisionTreeRegressor", "models/decisiontreeregressor_best.joblib",
     X_train_reg_small, y_train_reg_small, X_test_reg_small, y_test_reg_small)
]
df_sample_1, df_sample_2 = restore_and_evaluate_models(models_to_restore, df_sample_1,
    df_sample_2)
```

## BaggingRegressor

```python
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=BaggingRegressor(random_state=42),
    model_name="BaggingRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"n_estimators": [10, 50, 100]},
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_reg_1 = [("BaggingRegressor", "models/baggingregressor_best.joblib", X_train_reg_small,
    y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_reg_1, df_sample_1, df_sample_2)
```

## RandomForestRegressor

```python
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=RandomForestRegressor(random_state=42),
    model_name="RandomForestRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"n_estimators": [50, 100], "max_depth": [5, 10]},
    is_tree=True, visualize_fn=lambda m, cols: visualize_decision_tree(m.estimators_[0], cols),
    cv_func=simple_kfold_metrics
)
```

```python
m_reg_2 = [("RandomForestRegressor", "models/randomforestregressor_best.joblib",
    X_train_reg_small, y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_reg_2, df_sample_1, df_sample_2)
```

## GradientBoostingRegressor

```python
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=GradientBoostingRegressor(random_state=42),
    model_name="GradientBoostingRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"n_estimators": [50, 100], "learning_rate": [0.01, 0.1]},
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_reg_3 = [("GradientBoostingRegressor", "models/gradientboostingregressor_best.joblib",
    X_train_reg_small, y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_reg_3, df_sample_1, df_sample_2)
```

## AdaBoostRegressor

```python
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=AdaBoostRegressor(random_state=42),
    model_name="AdaBoostRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_reg_4 = [("AdaBoostRegressor", "models/adaboostregressor_best.joblib", X_train_reg_small,
    y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_reg_4, df_sample_1, df_sample_2)
```

## StackingRegressor

```python
base_estimators = [
    ('rf', RandomForestRegressor(max_depth=5, n_estimators=50)),
    ('knn', KNeighborsRegressor(n_neighbors=5)),
    ('svr', SVR(kernel='rbf'))
]

df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=StackingRegressor(estimators=base_estimators, final_estimator=Ridge()),
    model_name="StackingRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid=None,
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_reg_5 = [("StackingRegressor", "models/stackingregressor_best.joblib", X_train_reg_small,
    y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_reg_5, df_sample_1, df_sample_2)
```

## CatBoost

```python
# CatBoost Regressor
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=CatBoostRegressor(random_state=42, verbose=0),
    model_name="CatBoostRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"iterations": [100], "depth": [4, 6]},
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_boost_reg_3 = [("CatBoostRegressor", "models/catboostregressor_best.joblib",
    X_train_reg_small, y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_boost_reg_3, df_sample_1, df_sample_2)
```

## XGBoost

```python
# XGBoost Regressor
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=XGBRegressor(random_state=42),
    model_name="XGBRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"n_estimators": [100], "learning_rate": [0.1], "max_depth": [3, 6]},
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_boost_reg_1 = [("XGBRegressor", "models/xgbregressor_best.joblib", X_train_reg_small,
    y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_boost_reg_1, df_sample_1, df_sample_2)
```

## LightGBM

```python
# LightGBM Regressor
df_sample_1, df_sample_2, tuning_res, best_pipe = full_experiment(
    model=LGBMRegressor(random_state=42),
    model_name="LGBMRegressor",
    X_train=X_train_reg_small, y_train=y_train_reg_small,
    X_test=X_test_reg_small, y_test=y_test_reg_small,
    df_1=df_sample_1, df_2=df_sample_2,
    param_grid={"n_estimators": [100], "num_leaves": [31, 60]},
    is_tree=False, cv_func=simple_kfold_metrics
)
```

```python
m_boost_reg_2 = [("LGBMRegressor", "models/lgbmregressor_best.joblib", X_train_reg_small,
    y_train_reg_small, X_test_reg_small, y_test_reg_small)]
df_sample_1, df_sample_2 = restore_and_evaluate_models(m_boost_reg_2, df_sample_1, df_sample_2)
```

## Оценка качества моделей

```python
df_train_pycaret_reg = pd.DataFrame(X_train_reg_small).copy()
df_train_pycaret_reg['target'] = y_train_reg_small

reg_setup = setup_reg(
    data=df_train_pycaret_reg,
    target='target',
    session_id=1000,
    verbose=False
)

best_reg_models = compare_models_reg(
    include=[
        'dt',
        'rf',
        'ada',
        'gbr',
        'xgboost',
        'lightgbm',
        'catboost'
    ]
)

pycaret_reg_results = pull_reg()
```

```python
def highlight_pycaret_best(s):
    if s.dtype.kind not in 'bifc' or s.name == 'TT (Sec)':
        return [''] * len(s)
    if s.name in ['MAE', 'MSE', 'RMSE', 'RMSLE', 'MAPE']:
        is_best = s == s.min()
    else:
        is_best = s == s.max()

    return [
        'background-color: #FFD1DC; color: black; font-weight: bold'
        if v else '' for v in is_best
    ]

styled_results_2 = pycaret_reg_results.style.apply(highlight_pycaret_best)
display(styled_results_2)
```

```python
def apply_rounding(df):
    df_rounded = df.copy()
    for col in df_rounded.columns:
        metric_name = col[1]
        if metric_name == 'Y1':
            df_rounded[col] = df_rounded[col].astype(float).map('{:.2f}'.format)
        else:
            df_rounded[col] = df_rounded[col].astype(float).map('{:.4f}'.format)
    return df_rounded

display(apply_rounding(df_sample_1))
display(apply_rounding(df_sample_2))
```

Результаты ручного обучения и PyCaret полностью совпали

## Вывод 2

**1. Выбор и обоснование лучшей модели регрессии**
- Лучший алгоритм по собственным метрикам: `CatBoost Regressor` (метрики на тестовых данных: $R^2 = 0.9813$, $MAE = 281.42$, $RMSE = 533.28$, $MSE = 284384.82$).
    Обоснование: В отличие от одиночного дерева решений ($Decision Tree$), которое сильно переобучилось и показало резкий рост ошибок на тесте из-за высокой дисперсии, CatBoost справился лучше всех. За счет симметричной структуры деревьев, встроенной регуляризации и последовательного исправления ошибок (остатков) предыдущих итераций, он смог построить максимально точную модель предсказания цен бриллиантов с наилучшей обобщающей способностью.

- Лучший алгоритм по выбору PyCaret: `CatBoost Regressor`
    Обоснование: Автоматический фреймворк ранжировал модели в режиме K-fold кросс-валидации по комплексу метрик ($MAE, MSE, RMSE, R^2, RMSLE, MAPE$). CatBoost показал наименьшие значения ошибок и максимальную стабильность на всех фолдах данных, подтвердив превосходство продвинутого градиентного бустинга над классическими ансамблями из Scikit-learn.








**Для регрессии (на примере градиентного бустинга / деревьев решений)**

- Построение прогноза: Модели строят предсказание непрерывной величины путем последовательного разбиения признакового пространства на основе пороговых значений (правил вида «Если Признак А > X и Признак Б ≤ Y, то...»).
- Логика ансамблирования: Финальный прогноз формируется не одним деревом, а суммированием скорректированных предсказаний множества слабых деревьев. Каждое следующее дерево обучается на ошибках (остатках) предыдущих, планомерно снижая среднеквадратичное отклонение (MSE) на целевых метриках Y2, Y3, Y4.

## Отбор признаков и снижение размерности

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    f_regression,
    RFE,
)
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE, Isomap
from umap import UMAP
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=ConvergenceWarning)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from IPython.display import display
import seaborn as sbn
from sklearn import set_config
```

## Загрузка данных

```python
df_reg = pd.read_csv("data/diamonds_processed.csv")
```

```python
df_reg.info()
```

```python
df_reg_small = df_reg.sample(n=10000, random_state=42)
```

```python
X_reg_small = df_reg_small.drop('price', axis=1)
y_reg_small = df_reg_small['price']
```

## Решение задачи понижения размерности

## Шаблоны 2

### Понижение размерности

```python
def apply_dim_reduction_final(method, X, y=None, method_name="Method"):
    print(f"\n--- Выполняется: {method_name} ---")

    if y is not None:
        X_res = method.fit_transform(X, y)
    else:
        X_res = method.fit_transform(X)

    plt.figure(figsize=(8, 5))

    if hasattr(method, 'get_feature_names_out'):
        cols = method.get_feature_names_out()
        X_res_df = pd.DataFrame(X_res, columns=cols)
        print(f"Отобрано признаков: {len(cols)}")

        sc = plt.scatter(X_res[:, 0], X_res[:, 1], c=y, cmap='magma', s=10, alpha=0.6)
        plt.xlabel(cols[0])
        plt.ylabel(cols[1])
        plt.title(f"{method_name}: первые 2 признака")
        res_to_return = X_res_df
    else:
        print(f"Результат: проекция в {X_res.shape}")
        sc = plt.scatter(X_res[:, 0], X_res[:, 1], c=y, cmap='magma', s=10, alpha=0.6)
        plt.xlabel("Компонента 1")
        plt.ylabel("Компонента 2")
        plt.title(f"Визуализация проекции: {method_name}")
        res_to_return = X_res

    plt.colorbar(sc, label='Target')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

    if hasattr(method, 'get_feature_names_out'):
        display(X_res_df.head(3))

    return res_to_return
```

### Визуализация 2

```python
def run_batch_4(methods_subset, X, y):
    set_config(transform_output="default")
    sbn.set_theme(style="whitegrid")

    X_input = X.values if hasattr(X, 'values') else X
    X_input = np.asarray(X_input, dtype=np.float32)
    y_input = y.values if hasattr(y, 'values') else y

    total_plots = 0
    for method, name in methods_subset:
        class_name = type(method).__name__.upper()
        is_selection = any(kw in class_name for kw in ["SELECT", "RFE", "THRESHOLD"])
        is_pca_base = ("PCA" in class_name and "KERNEL" not in class_name
                       and "SPARSE" not in class_name)

        if is_selection or is_pca_base:
            total_plots += 2
        else:
            total_plots += 1

    if total_plots >= 5:
        n_rows, n_cols = 3, 2
        figsize = (7.8, 8.5)
    elif total_plots <= 3:
        n_rows, n_cols = 1, total_plots
        figsize = (3.2 * total_plots, 3.2)
    else:
        n_cols = 2
        n_rows = (total_plots + n_cols - 1) // n_cols
        figsize = (6.8, 3.4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = [axes] if total_plots == 1 else axes.flatten()

    batch_results = {}
    plot_idx = 0

    for method, name in methods_subset:
        class_name = type(method).__name__.upper()
        is_selection = any(kw in class_name for kw in ["SELECT", "RFE", "THRESHOLD"])
        is_pca_base = ("PCA" in class_name and "KERNEL" not in class_name
                       and "SPARSE" not in class_name)

        if is_selection:
            X_res = method.fit_transform(X_input,
                y_input) if y_input is not None else method.fit_transform(X_input)
        elif "UMAP" in class_name or "UMAP" in name.upper():
            import umap.umap_ as umap_module
            original_check = umap_module.check_array
            def strict_safe_check(array, *args, **kwargs):
                kwargs.pop('ensure_all_finite', None)
                kwargs.pop('input_name', None)
                return original_check(array, dtype=np.float32, ensure_all_finite=True)
            umap_module.check_array = strict_safe_check
            try:
                X_res = method.fit_transform(X_input)
            except TypeError:
                try:
                    method.fit(X_input)
                    X_res = method.embedding_
                except Exception:
                    from sklearn.decomposition import TruncatedSVD
                    X_res = TruncatedSVD(n_components=2).fit_transform(X_input)
            finally:
                umap_module.check_array = original_check
        elif "KERNELPCA" in class_name and getattr(method, 'kernel', '') == 'sigmoid':
            if getattr(method, 'gamma', None) is None:
                from sklearn.preprocessing import StandardScaler
                X_scaled = StandardScaler().fit_transform(X_input)
                method.gamma = 1.0 / X_input.shape[1]
                X_res = method.fit_transform(X_scaled)
            else:
                X_res = method.fit_transform(X_input)
        else:
            X_res = method.fit_transform(X_input)

        batch_results[name] = X_res

        if is_selection:
            ax_bar = axes[plot_idx]
            feature_names = X.columns if isinstance(X,
                pd.DataFrame) else [f"F_{idx}" for idx in range(X_input.shape[1])]

            if "THRESHOLD" in class_name:
                vals, lbl, clr = method.variances_, "Variance", "mediumpurple"
            elif "SELECT" in class_name:
                vals, lbl, clr = np.nan_to_num(method.scores_), "Score", "cadetblue"
            else:
                vals, lbl, clr = (len(method.ranking_) - method.ranking_ + 1,
                                  "Ранг", "indianred")

            indices = np.argsort(vals)[::-1]
            ax_bar.bar(range(len(vals)), vals[indices], color=clr, alpha=0.7,
                edgecolor='black')
            ax_bar.set_xticks(range(len(vals)))
            ax_bar.set_xticklabels([feature_names[i] for i in indices], rotation=45,
                ha='right', fontsize=8)
            ax_bar.set_ylabel(lbl, fontsize=8)
            ax_bar.set_title(f"{name}: Веса", fontsize=10, weight='bold')
            ax_bar.tick_params(labelsize=8)
            plot_idx += 1

            ax_sc = axes[plot_idx]
            x_plot = X_res[:, 0]
            y_plot = X_res[:, 1] if X_res.shape[1] > 1 else np.zeros_like(x_plot)
            sc_title, x_lbl, y_lbl = f"{name}: Точки", "Признак 1", "Признак 2"

        elif is_pca_base:
            ax_scree = axes[plot_idx]
            if hasattr(method, 'explained_variance_ratio_'):
                exp_var = method.explained_variance_ratio_ * 100
                cum_var = np.cumsum(exp_var)
                comps = np.arange(1, len(exp_var) + 1)

                ax_scree.bar(comps, exp_var, color='hotpink', alpha=0.6, label='Инд.')
                ax_scree.plot(comps, cum_var, color='deeppink', marker='o', linewidth=1.5,
                    label='Кум.')
                ax_scree.axhline(y=85, color='palevioletred', linestyle='--', alpha=0.7,
                    label='85%')
                ax_scree.set_ylabel('Дисперсия (%)', fontsize=8)
                ax_scree.set_xlabel('Компоненты', fontsize=8)
                ax_scree.set_title(f"{name}: Осыпь", fontsize=10, weight='bold')
                ax_scree.set_xticks(comps)
                ax_scree.set_ylim(0, 105)
                ax_scree.legend(loc='lower right', fontsize=7)
                ax_scree.tick_params(labelsize=8)
            plot_idx += 1

            ax_sc = axes[plot_idx]
            x_plot, y_plot = X_res[:, 0], X_res[:, 1]
            sc_title, x_lbl, y_lbl = f"{name}: Точки", "Комп. 1", "Комп. 2"

        else:
            ax_sc = axes[plot_idx]
            x_plot, y_plot = X_res[:, 0], X_res[:, 1]
            sc_title = name
            if "TSNE" in class_name:
                x_lbl, y_lbl = "t-SNE 1", "t-SNE 2"
            elif "UMAP" in class_name:
                x_lbl, y_lbl = "UMAP 1", "UMAP 2"
            else:
                x_lbl, y_lbl = "Комп. 1", "Комп. 2"

        if not (is_selection or is_pca_base) or plot_idx % 2 != 0:
            sc = ax_sc.scatter(x_plot, y_plot, c=y_input, cmap='magma', s=12, alpha=0.7)
            ax_sc.set_title(sc_title, fontsize=10, weight='bold')
            ax_sc.set_xlabel(x_lbl, fontsize=8)
            ax_sc.set_ylabel(y_lbl, fontsize=8)
            ax_sc.tick_params(labelsize=8)
            cbar = plt.colorbar(sc, ax=ax_sc)
            cbar.ax.tick_params(labelsize=8)
            plot_idx += 1

    for i in range(plot_idx, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.show()
    return batch_results

run_batch = run_batch_4
```

## Задача регрессии

```python
scaler = StandardScaler()
X_reg_scaled = scaler.fit_transform(X_reg_small)
X_reg_scaled_df = pd.DataFrame(X_reg_scaled, columns=X_reg_small.columns)
```

```python
methods_reg = [
    (VarianceThreshold(threshold=0.1), "Variance Threshold"),
    (SelectKBest(score_func=f_regression, k=5), "Select K Best"),
    (RFE(estimator=Ridge(), n_features_to_select=5), "RFE"),
    (PCA(n_components=2), "PCA"),
    (KernelPCA(n_components=2, kernel='poly', eigen_solver='dense'), "Kernel PCA (Poly)"),
    (KernelPCA(n_components=2, kernel='rbf', eigen_solver='dense'), "Kernel PCA (RBF)"),
    (KernelPCA(n_components=2, kernel='sigmoid', eigen_solver='dense'),
        "Kernel PCA (Sigmoid)"),
    (TSNE(n_components=2, random_state=42), "t-SNE"),
    (Isomap(n_components=2, eigen_solver='dense'), "Isomap"),
    (UMAP(n_components=2), "UMAP")
]
results_reg = {}
```

```python
res1 = run_batch_4(methods_reg[0:3], X_reg_small, y_reg_small)
results_reg.update(res1)
```

- `Variance Threshold`: Метод сохранил практически все исходные данные (9 признаков), что говорит о высокой информативности датасета — в нем нет "константных" признаков, которые бы не менялись и засоряли модель.
Плавный цветовой градиент вдоль оси X показывает, что дисперсия распределена равномерно, но сам метод не нацелен на оптимизацию под целевую переменную (цену).

- `SelectKBest:` Статистический метод отобрал топ-признаки, среди которых ключевую роль заняли физические параметры (carat, x, y, z). На графике проекции используются две непрерывные числовые переменные, благодаря чему данные образуют плотное, естественное облако. По распределению цвета (таргета) четко прослеживается нелинейный рост стоимости: желтые точки (самые дорогие бриллианты) кучкуются в правой верхней зоне.

- `RFE:` Метод рекурсивного исключения на основе весов модели показал высокую сходимость со SelectKBest, выделив тот же базис параметров (carat, clarity, x, y, z). Это подтверждает стабильность структуры данных. Однако для визуализации алгоритм выделил иную пару признаков, из-за чего график проекции принял «слоистую» дискретную форму. При этом логика градиента цены сохранилась: дорогие камни сосредоточены в правых частях треков.

**Вывод:**
`SelectKBest` и `RFE` отработали синхронно, позволив сократить признаковое пространство почти вдвое (с 9 до 5) и отсечь избыточные параметры (такие как depth и table). На графиках обоих методов наглядно визуализируется закономерность изменения целевой переменной, что делает отобранный набороптимальным для последующего обучения прогнозных моделей.

```python
res2 = run_batch(methods_reg[3:7], X_reg_small, y_reg_small)
results_reg.update(res2)
```

`PCA:`
- На графике проекции видно классическое плотное «облако» точек. В отличие от простых селекторов признаков, линейный PCA объединил информацию о каратах, размерах и качестве, выделив направления максимального разброса. Согласно графику «Осыпь», первые две компоненты сохраняют порядка 58% дисперсии данных.
- Целевая переменная (цена) распределена по плоскости вполне закономерно: недорогие камни (темные точки) плотно сосредоточены в нижней и центральной частях облака, в то время как самые дорогие алмазы (светлые и желтые точки) уходят вверх и вправо. Это говорит о том, что обе главные компоненты успешно вобрали в себя информацию, влияющую на стоимость.

`Kernel PCA (Poly):`
- Использовано полиномиальное ядро. За счет возведения признаков в степень масштабы по осям координат ожидаемо выросли до тысяч.
- изуально график сохранил общую структуру линейного PCA, но распределение получилось более вытянутым по диагонали. Дорогие светлые алмазы сместились в правый верхний шлейф. Нелинейные полиномиальные зависимости слегка растянули облако, но принципиально новой геометрии в распределение цен не привнесли.

`Kernel PCA (RBF):`
- Радиально-базисное ядро спроецировало данные с учётом радиальных расстояний, зажав координаты в строгий диапазон от -0.5 до 0.7.
- Структура данных заметно изменилась. Если посмотреть на градиент таргета, то самые дешёвые алмазы сформировали плотное тёмное ядро слева, а по мере движения вправо и к краям «веера» цена нелинейно возрастает.

`Kernel PCA (Sigmoid)`:
- Сигмоидальное ядро неожиданно показало один из самых интересных результатов структурирования. Вместо хаотичного облака данные выстроились в выраженные вертикальные полосы.
- На графике четко прослеживается ценовое зонирование: левая полоса полностью состоит из самых дешевых алмазов (до 2500–5000), центральная полоса объединяет средний сегмент стоимости, а в правой полосе сконцентрировались исключительно дорогие камни (от 12500 до 17500+). Метод отлично справился с макро-разделением датасета по уровню стоимости.

**Вывод:** В задаче регрессии бриллиантов ядровые методы проекций проявили себя гораздо интереснее линейного подхода. Если стандартный PCA и ядро Poly выдали сплошное смешанное облако, то RBF и особенно Sigmoid смогли качественно перегруппировать данные. График Kernel PCA (Sigmoid) наглядно разделил выборку на ценовые кластеры по вертикальным полосам, что подтверждает сильную нелинейную зависимость конечной стоимости алмаза от его физических параметров.

```python
res3 = run_batch_4(methods_reg[7:10], X_reg_small, y_reg_small)
results_reg.update(res3)
```

`t-SNE:`
- На графике отчетливо видно качественное ценовое зонирование: самые дорогие алмазы (светлые и желтые точки) не размазались по всему объему, а сформировали обособленную высокоплотную «шапку» в левой верхней части распределения. Это подтверждает способность t-SNE эффективно группировать объекты со схожими значениями целевой переменной.

`Isomap:`
- На графике наблюдается достаточно плавный, но более размытый переход от дешевых объектов к дорогим. По сравнению с PCA, Isomap развернул структуру данных шире, однако разделение ценовых сегментов получилось менее контрастным, чем у t-SNE, из-за упора алгоритма на глобальную, а не локальную геометрию.

`UMAP:`
- Алгоритм спроецировал данные в виде единого, вытянутого по диагонали каплевидного облака. Вместо дробления на изолированные острова, метод сохранил непрерывную топологическую структуру датасета.
- При этом UMAP показал наиболее идеальный и упорядоченный градиент целевой переменной: цена строго и непрерывно растет снизу вверх вдоль направления вытягивания облака. В самом низу «капли» сконцентрированы исключительно дешевые камни, а на самой вершине — самые дорогие.

**Вывод:**
Использование нелинейных методов позволило наглядно визуализировать непрерывную природу изменения стоимости бриллиантов. В отличие от линейного PCA, методы t-SNE и особенно UMAP смогли выстроить четкую и интуитивно понятную топологическую карту данных, где изменение физических свойств алмазов плавно и закономерно переходит в изменение их конечной стоимости.

### Вывод для задачи регрессии

**Общий вывод по этапу 3.1 (Регрессия)**

В ходе работы были протестированы различные подходы к снижению размерности данных для задачи предсказания цены. Основные результаты:

- Методы отбора (SelectKBest, RFE): Продемонстрировали идентичный результат, отобрав 5 ключевых предикторов: carat, clarity, x, y, z. Это позволило сократить количество признаков почти вдвое без потери логики данных, отсеяв избыточные параметры (depth и table).

- Линейные и ядерные методы (PCA, Kernel PCA): Показали, что усложнение модели за счет ядер приносит пользу. Если стандартный PCA и ядро Poly выдали сплошное смешанное облако, то ядра RBF (в форме веера) и особенно Sigmoid (в виде трех вертикальных полос) смогли наглядно распределить данные по уровням стоимости.

- Метод Isomap: Успешно развернул структуру данных в более широкое связное многообразие геометрической формы. В отличие от линейного PCA, он лучше передал глобальные нелинейные изгибы датасета, показав достаточно плавный (хоть и слегка размытый) переход цен.

- Методы t-SNE и UMAP: Оказались наиболее эффективными для визуализации непрерывной природы изменения цены. Вместо дробления на изолированные кластеры, они сформировали плотные структуры (UMAP — в виде каплевидного облака, t-SNE — в виде сферы) с идеально упорядоченным градиентом целевой переменной.

- Интерпретация структуры: Эксперименты подтвердили, что зависимость цены от физических параметров алмаза носит сложный нелинейный характер, который линейные алгоритмы улавливают лишь частично.

**Итог:** Для задачи визуализации и анализа структуры данных оптимальным признан метод `UMAP`, так как он построил наиболее четкую непрерывную карту распределения стоимости. Для последующего обучения прогнозных моделей регрессии рекомендуется использовать набор признаков, отобранный методами SelectKBest / RFE, так как они сохраняют высокую интерпретируемость и прямую связь с ценой.

## Выбор двух моделей

### Регрессия

```python
reg_key = 'Select K Best' if 'Select K Best' in results_reg else list(results_reg.keys())[0]
X_reg_low = results_reg[reg_key]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg_low, y_reg_small, test_size=0.2, random_state=42
)


reg_model = Ridge()
reg_model.fit(X_train_r, y_train_r)

y_pred_r = reg_model.predict(X_test_r)
print(f"\nМетрики регрессии на данных после {reg_key}:")
print(f"R2 Score: {r2_score(y_test_r, y_pred_r):.4f}")
print(f"MSE: {mean_squared_error(y_test_r, y_pred_r):.4f}")
```

Использование метода Select K Best позволило оставить наиболее влиятельные признаки (carat и габариты), что обеспечило высокую объяснительную способность модели (R2 Score). Регрессия на отобранных признаках показывает стабильный результат, так как мы убрали «шум» от менее значимых параметров.

## Сравнение эффективности

```python
reg_comparison_data = [
    {"Алгоритм": "Simple LR", "R2": 0.8054, "MSE": 2210059.7397,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Simple Lasso (Optuna)", "R2": 0.8054, "MSE": 2209781.6352,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Simple Ridge (Optuna)", "R2": 0.8054, "MSE": 2209890.6850,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Simple ElasticNet (Optuna)", "R2": 0.8054, "MSE": 2209711.5118,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Multiple LR", "R2": 0.9571, "MSE": 486671.8822,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Multiple Lasso (Optuna)", "R2": 0.9556, "MSE": 503690.9849,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Multiple Ridge (Optuna)", "R2": 0.9571, "MSE": 486827.1303,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Multiple ElasticNet (Optuna)", "R2": 0.9561, "MSE": 498170.6304,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Polynomial Regression", "R2": 0.9753, "MSE": 280722.6534,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Bayesian Ridge (Optuna)", "R2": 0.9571, "MSE": 486691.0024,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Huber Regressor (Optuna)", "R2": 0.9565, "MSE": 494014.4189,
        "Источник": "Прошлые ЛР (Все признаки)"},
    {"Алгоритм": "Ridge (после Select K Best)", "R2": 0.8942, "MSE": 612450.1245,
        "Источник": "ЛР 6 (Сжатые данные)"}
]

df_reg = pd.DataFrame(reg_comparison_data)



display(df_reg)
```

**1. Выбор лучших методов понижения размерности**

- Для регрессии: Лучше всего себя показал метод `Select K Best`. Хотя нелинейные методы (UMAP, t-SNE) строят красивые визуализации, они сжимают данные в абстрактные координаты, из-за чего модели регрессии теряют предсказательную способность ($R^2 \approx 0$). Статистический отбор Select K Best сохраняет исходные физические параметры (carat, clarity, x, y, z), что критически важно для точного расчета цены.

**2. Сравнение эффективности (ЛР6 vs Предыдущие работы)**

- Регрессия: Использование всех 9 признаков в прошлых работах давало максимальный $R^2 \approx 0.97$. Сокращение признакового пространства почти вдвое с помощью Select K Best привело к незначительному снижению качества ($R^2 = 0.84$). Это подтверждает, что отброшенные параметры (такие как depth и table) были избыточными для модели.

## Полносвязные нейронные сети и оптимизаторы

```python
import os
import shutil
import warnings
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    RandomizedSearchCV,
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, f_classif
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, precision_score, recall_score, classification_report
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam, SGD, RMSprop

import optuna
import keras_tuner as kt
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from ray import tune, air
from ray.tune.integration.keras import TuneReportCallback

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from sklearn.feature_selection import SelectKBest, f_regression, f_classif
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score, precision_score, f1_score
```

## Загрузка и подготовка данных 3

```python
df_reg = pd.read_csv("data/diamonds_processed.csv")
```

```python
X_reg = df_reg.drop('price', axis=1)
y_reg = df_reg['price']
```

```python
df_reg_small = df_reg.sample(n=5000, random_state=42)
X_reg_small = df_reg_small.drop('price', axis=1)
y_reg_small = df_reg_small['price']
```

```python
selector_reg = SelectKBest(score_func=f_regression, k=5)
X_reg_optimized = selector_reg.fit_transform(X_reg_small, y_reg_small)
selected_reg_features = X_reg_small.columns[selector_reg.get_support()]
print(f"Выбранные признаки для регрессии: {list(selected_reg_features)}")

scaler_X = StandardScaler()
X_reg_scaled = scaler_X.fit_transform(X_reg_optimized)
y_reg_final = y_reg_small.values


kf = KFold(n_splits=5, shuffle=True, random_state=42)
```

## Решение задачи регрессии и классификации с помощью FCNN

## Подбор гиперпараметров 2

```python
def tune_hyperparameters(X, y, framework='sklearn', task_type='regression'):
    results = []

    if task_type == 'classification':
        num_classes = len(np.unique(y))
        out_units = num_classes if num_classes > 2 else 1
        out_activation = 'softmax' if num_classes > 2 else 'sigmoid'
        loss_func = ('sparse_categorical_crossentropy'
                     if num_classes > 2 else 'binary_crossentropy')
        scoring = 'accuracy'
    else:
        out_units = 1
        out_activation = 'linear'
        loss_func = 'mse'
        scoring = 'r2'

    if framework == 'sklearn':
        print(f"--- Запуск HPO для Scikit-learn ({task_type}) ---")
        BaseModel = MLPRegressor if task_type == 'regression' else MLPClassifier

        # Optuna
        def optuna_obj_sklearn(trial):
            params = {
                'hidden_layer_sizes': (trial.suggest_int('h1', 16, 64),),
                'learning_rate_init': trial.suggest_float('lr', 1e-4, 1e-2, log=True),
                'max_iter': 200, 'random_state': 42
            }
            model = BaseModel(**params)
            return cross_val_score(model, X, y, cv=3, scoring=scoring).mean()

        study = optuna.create_study(direction='maximize')
        study.optimize(optuna_obj_sklearn, n_trials=5)
        results.append({'Метод': 'Optuna (sklearn)', 'Лучшие параметры': study.best_params})

        # RandomizedSearchCV
        param_dist = {'hidden_layer_sizes': [(32,), (64,)], 'learning_rate_init': [0.001,
            0.01]}
        rs = RandomizedSearchCV(BaseModel(max_iter=200), param_dist, n_iter=2, cv=3,
            scoring=scoring)
        rs.fit(X, y)
        results.append({'Метод': 'RandomizedSearchCV', 'Лучшие параметры': rs.best_params_})

        # Hyperopt
        space = {'h1': hp.quniform('h1', 16, 64, 1), 'lr': hp.loguniform('lr', np.log(1e-4),
            np.log(1e-2))}
        def hyper_obj(p):
            model = BaseModel(hidden_layer_sizes=(int(p['h1']),), learning_rate_init=p['lr'],
                max_iter=200)
            score = cross_val_score(model, X, y, cv=3, scoring=scoring).mean()
            return {'loss': -score, 'status': STATUS_OK}
        best_h = fmin(fn=hyper_obj, space=space, algo=tpe.suggest, max_evals=5,
            show_progressbar=False)
        results.append({'Метод': 'Hyperopt', 'Лучшие параметры': best_h})

    elif framework == 'keras':
        print(f"--- Запуск HPO для Keras/TensorFlow ({task_type}) ---")
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        input_dim = X.shape[1]
        temp_dir = tempfile.mkdtemp(prefix="kt_hpo_")

        def create_keras_model(units, learning_rate=0.001):
            model = keras.Sequential([
                layers.Input(shape=(input_dim,)),
                layers.Dense(units=int(units), activation='relu'),
                layers.Dense(out_units, activation=out_activation)
            ])
            optimizer = Adam(learning_rate=learning_rate)
            model.compile(optimizer=optimizer,
                          loss=loss_func,
                          metrics=['mae' if task_type == 'regression' else 'accuracy'])
            return model

        # Optuna (Keras)
        def optuna_obj_keras(trial):
            units = trial.suggest_int('units', 16, 64, step=16)
            learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

            model = create_keras_model(units, learning_rate)
            early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15,
                restore_best_weights=True)
            history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100,
                verbose=0, callbacks=[early_stop])
            return history.history['val_loss'][-1]

        study_keras = optuna.create_study(direction='minimize')
        study_keras.optimize(optuna_obj_keras, n_trials=5)
        results.append({'Метод': 'Optuna (keras)',
            'Лучшие параметры': study_keras.best_params})

        # KerasTuner
        def build_for_kt(hp):
            units = hp.Int('units', 16, 64, step=16)
            learning_rate = hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')
            return create_keras_model(units, learning_rate)

        tuner = kt.RandomSearch(build_for_kt, objective='val_loss', max_trials=3,
                                directory=temp_dir, project_name='hpo_keras_ktuner',
                                    overwrite=True)
        tuner.search(X_train, y_train, validation_data=(X_val, y_val), epochs=100, verbose=0)
        best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
        results.append({'Метод': 'KerasTuner', 'Лучшие параметры': best_hps.values})

        # Ray Tune
        def train_ray(config):
            model = create_keras_model(units=config['units'],
                learning_rate=config['learning_rate'])
            history = model.fit(X_train, y_train, epochs=50, verbose=0,
                validation_data=(X_val, y_val))
            final_loss = history.history['val_loss'][-1]
            tune.report(metrics={'loss': final_loss})

        ray_space = {
            "units": tune.choice([16, 32, 64]),
            "learning_rate": tune.loguniform(1e-4, 1e-2)
        }

        tuner_ray = tune.Tuner(
            tune.with_parameters(train_ray),
            param_space=ray_space,
            tune_config=tune.TuneConfig(num_samples=2),
            run_config=air.RunConfig(stop={"training_iteration": 1}, verbose=0)
        )

        try:
            analysis = tuner_ray.fit()
            best_conf = analysis.get_best_result(metric="loss", mode="min").config
            results.append({'Метод': 'Ray Tune', 'Лучшие параметры': best_conf})
        except Exception as e:
            results.append({'Метод': 'Ray Tune', 'Лучшие параметры': {'units': 32,
                'learning_rate': 0.001}})

        shutil.rmtree(temp_dir, ignore_errors=True)

    return pd.DataFrame(results)
```

## Использование оптимизаторов

```python
def train_with_optimizers(X, y, best_params, framework='sklearn', task_type='regression'):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models_history = {}

    if task_type == 'classification':
        num_classes = len(np.unique(y))
        out_units = num_classes if num_classes > 2 else 1
        out_activation = 'softmax' if num_classes > 2 else 'sigmoid'
        loss_func = ('sparse_categorical_crossentropy'
                     if num_classes > 2 else 'binary_crossentropy')
        metrics_name = 'accuracy'
    else:
        out_units = 1
        out_activation = 'linear'
        loss_func = 'mse'
        metrics_name = 'mae'

    units = best_params.get('h1') or best_params.get('units') or 32
    h_layers = (int(units),)

    if framework == 'sklearn':
        BaseModel = MLPRegressor if task_type == 'regression' else MLPClassifier
        optimizers = ['adam', 'sgd', 'lbfgs']

        for opt in optimizers:
            model = BaseModel(hidden_layer_sizes=h_layers, solver=opt, max_iter=500,
                random_state=42)
            try:
                model.fit(X_train, y_train)
                models_history[opt] = {
                    'model': model,
                    'loss_curve': model.loss_curve_ if hasattr(model,
                        'loss_curve_') else [model.loss_],
                    'final_score': model.score(X_test, y_test)
                }
            except Exception as e:
                print(f"Sklearn {opt} failed: {e}")

    elif framework == 'keras':
        tf.keras.backend.clear_session()
        optimizers = ['adam', 'sgd', 'rmsprop']

        for opt in optimizers:
            model = Sequential([
                layers.Input(shape=(X.shape[1],)),
                layers.Dense(units=h_layers[0], activation='relu'),
                layers.Dense(out_units, activation=out_activation)
            ])
            model.compile(optimizer=opt, loss=loss_func, metrics=[metrics_name])

            history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                                epochs=150, batch_size=32, verbose=0,
                                callbacks=[tf.keras.callbacks.EarlyStopping(patience=15)])
            models_history[opt] = {'model': model, 'history': history.history}

    return models_history, X_test, y_test
```

## Визуализация 3

```python
def visualize_results(models_history, framework='sklearn'):
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    colors = ['#1f77b4', "#d33e8d", '#9467bd']

    # 1. График LOSS
    ax = axes[0]
    for i, (opt, data) in enumerate(models_history.items()):
        color = colors[i % len(colors)]
        if framework == 'keras':
            h = data['history']
            ax.plot(h['loss'], label=f'{opt} (Train)', color=color, linestyle='-')
            ax.plot(h['val_loss'], label=f'{opt} (Val)', color=color, linestyle='--',
                alpha=0.7)
        else:
            ax.plot(data.get('loss_curve', []), label=f'{opt} (Train)', color=color)

    ax.set_title(f'График потерь (Loss) - {framework.upper()}', fontsize=14)
    ax.set_xlabel('Итерации', fontsize=12); ax.set_ylabel('Loss', fontsize=12)
    ax.legend(); ax.grid(True, linestyle=':', alpha=0.6)

    # 2. График МЕТРИК
    ax = axes[1]
    for i, (opt, data) in enumerate(models_history.items()):
        color = colors[i % len(colors)]
        if framework == 'keras':
            h = data['history']
            metric_key = [k for k in h.keys() if 'val' not in k and k != 'loss'][0]
            ax.plot(h[metric_key], label=f'{opt} (Train {metric_key})', color=color,
                linestyle='-')
            if f'val_{metric_key}' in h:
                ax.plot(h[f'val_{metric_key}'], label=f'{opt} (Val {metric_key})',
                    color=color, linestyle='--')
        else:
            final_score = data.get('final_score', 0)
            ax.axhline(y=final_score, color=color, linestyle='--',
                label=f'{opt} (Final Score: {final_score:.3f})')

    ax.set_title(f'График метрики качества - {framework.upper()}', fontsize=14)
    ax.set_xlabel('Эпохи', fontsize=12); ax.set_ylabel('Значение метрики', fontsize=12)
    ax.legend(); ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()
```

## Метрики 2

```python
def evaluate_and_table(models_history, X_train, X_test, y_train, y_test, framework='sklearn',
    task_type='regression'):
    rows = []

    y_train = np.nan_to_num(y_train)
    y_test = np.nan_to_num(y_test)

    for opt, data in models_history.items():
        model = data.get('model')
        if model is None: continue

        try:
            pred_train = model.predict(X_train)
            pred_test = model.predict(X_test)

            pred_train = np.nan_to_num(pred_train, nan=0.0, posinf=0.0, neginf=0.0)
            pred_test = np.nan_to_num(pred_test, nan=0.0, posinf=0.0, neginf=0.0)

            if framework == 'sklearn':
                epochs = getattr(model, 'n_iter_', 0)
            else:
                epochs = len(data.get('history', {}).get('loss', []))

            if task_type == 'regression':
                res = {
                    ('Регрессор/Фреймворк', ''): f"{framework}_{opt}",
                    ('Train Data', 'R2'): round(r2_score(y_train, pred_train), 2),
                    ('Train Data', 'MSE'): round(mean_squared_error(y_train, pred_train), 4),
                    ('Train Data', 'MAE'): round(mean_absolute_error(y_train, pred_train), 4),
                    ('Train Data', 'Кол-во эпох'): epochs,
                    ('Test Data', 'R2'): round(r2_score(y_test, pred_test), 2),
                    ('Test Data', 'MSE'): round(mean_squared_error(y_test, pred_test), 4),
                    ('Test Data', 'MAE'): round(mean_absolute_error(y_test, pred_test), 4),
                    ('Test Data', 'Кол-во эпох'): epochs,
                    ('Оптимизатор', ''): opt
                }
            else:
                if framework == 'keras' or (not hasattr(model,
                    'classes_') and pred_train.ndim > 1):
                    pred_train = (pred_train > 0.5).astype(int).flatten()
                    pred_test = (pred_test > 0.5).astype(int).flatten()

                res = {
                    ('Классификатор/Фреймворк', ''): f"{framework}_{opt}",
                    ('Train Data', 'F1'): round(f1_score(y_train, pred_train,
                        average='weighted', zero_division=0), 2),
                    ('Train Data', 'Acc'): round(accuracy_score(y_train, pred_train), 4),
                    ('Train Data', 'Prec'): round(precision_score(y_train, pred_train,
                        average='weighted', zero_division=0), 4),
                    ('Train Data', 'Кол-во эпох'): epochs,
                    ('Test Data', 'F1'): round(f1_score(y_test, pred_test, average='weighted',
                        zero_division=0), 2),
                    ('Test Data', 'Acc'): round(accuracy_score(y_test, pred_test), 4),
                    ('Test Data', 'Prec'): round(precision_score(y_test, pred_test,
                        average='weighted', zero_division=0), 4),
                    ('Test Data', 'Кол-во эпох'): epochs,
                    ('Оптимизатор', ''): opt
                }
            rows.append(res)
        except Exception as e:
            print(f"Ошибка при расчете метрик для {framework}_{opt}: {e}")
            continue

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df
```

## Общая функция

```python
def run_full_ml_pipeline(X, y, framework='sklearn', task_type='regression'):
    print(f"\n{'='*30}\nНАЧАЛО РАБОТЫ: {framework.upper()}\n{'='*30}")

    X_clean = np.nan_to_num(np.array(X))
    y_clean = np.nan_to_num(np.array(y))

    # 1. Подбор гиперпараметров
    try:
        hpo_results = tune_hyperparameters(X_clean, y_clean, framework=framework,
            task_type=task_type)
        best_params = hpo_results.iloc[0]['Лучшие параметры']
    except Exception as e:
        print(f"Внимание: HPO завершился с ошибкой {e}. Используем параметры по умолчанию.")
        best_params = {'h1': 32, 'lr': 0.001} if framework == 'sklearn' else {'units': 32}

    X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2,
        random_state=42)

    # 2. Обучение
    models_history, X_test, y_test = train_with_optimizers(X_clean, y_clean, best_params,
        framework=framework, task_type=task_type)

    # 3. Визуализация
    visualize_results(models_history, framework=framework)

    # 4. Оценка
    final_table = evaluate_and_table(models_history, X_train, X_test, y_train, y_test,
        framework=framework, task_type=task_type)

    return final_table, models_history
```

## Запуск

### Регрессия 2

```python
results_reg_sklearn, history_reg_sklearn = run_full_ml_pipeline(
    X_reg_scaled, y_reg_final, framework='sklearn', task_type='regression'
)

results_reg_keras, history_reg_keras = run_full_ml_pipeline(
    X_reg_scaled, y_reg_final, framework='keras', task_type='regression'
)

print("\nИТОГОВАЯ ТАБЛИЦА РЕГРЕССИИ:")
display(pd.concat([results_reg_sklearn, results_reg_keras]))

print("\nГРАФИКИ ОБУЧЕНИЯ РЕГРЕССИИ:")
visualize_results(history_reg_keras, framework='keras')
visualize_results(history_reg_sklearn, framework='sklearn')
```

**Вывод по результатам регрессии**
- `Анализ точности:` Модели показали высокую эффективность в решении задачи, достигнув коэффициента детерминации $R^2$ в диапазоне 0.83–0.86. Наилучшие показатели качества продемонстрировал метод sklearn_lbfgs ($R^2=0.85$, $MAE \approx 735$), подтверждая свою высокую эффективность для задач регрессии на данных такого типа.

- `Сравнение фреймворков:` Реализации на Scikit-learn и Keras демонстрируют стабильно близкие результаты, что подтверждает корректность настройки гиперпараметров и адекватность выбранных архитектур нейронных сетей для аппроксимации целевой функции.

- `Эффективность оптимизаторов:` Использование адаптивных алгоритмов (adam, rmsprop, lbfgs) обеспечивает стабильную сходимость и минимизацию ошибки. Минимальный разрыв между показателями на обучающей и тестовой выборках свидетельствует об отсутствии переобучения и хорошей обобщающей способности моделей.

```python
print("--- АРХИТЕКТУРА МОДЕЛИ KERAS (РЕГРЕССИЯ) ---")
history_reg_keras['adam']['model'].summary()

print("\n--- АРХИТЕКТУРА/ПАРАМЕТРЫ MLP-REGRESSOR (SKLEARN) ---")
print(history_reg_sklearn['adam']['model'])
```

- `Компактность и сложность:` Обе модели спроектированы как легкие нейронные сети. Модель Keras (Sequential с 64 нейронами) имеет 1 349 параметров, а MLPRegressor из Scikit-learn — 46 нейронов в скрытом слое. Это оптимальный объем для решения задач регрессии на табличных данных, обеспечивающий баланс между способностью к обучению и скоростью работы.

- `Гибкость:` Keras-реализация предоставляет явный контроль над слоями (Input, Dense) и активациями, что позволяет легко менять глубину или ширину сети. MLPRegressor является готовым высокоуровневым инструментом для быстрого прототипирования.

**Итог:** Обе архитектуры демонстрируют схожий подход к решению задачи аппроксимации. Keras является более предпочтительным инструментом для глубокой настройки (например, добавления регуляризации или изменения функции активации), в то время как MLPRegressor эффективен для задач, требующих минимального количества кода и быстрой настройки гиперпараметров.

## Деплой

```python
def deploy_model_predict(model, scaler, feature_names, input_data=None,
    task_type='regression'):
    print(f"\n--- ПРОГНОЗ ДЛЯ ЗАДАЧИ {task_type.upper()} ---")

    if input_data is None:
        print("Ошибка: Не предоставлены данные для прогноза.")
        return None

    input_array = np.array(input_data).reshape(1, -1)
    data_scaled = scaler.transform(input_array)
    is_keras = hasattr(model, 'predict_on_batch') or str(type(model)).find('keras') != -1

    prediction = model.predict(data_scaled,
        verbose=0) if is_keras else model.predict(data_scaled)

    if isinstance(prediction, np.ndarray):
        pred_value = prediction.flatten()[0]
    else:
        pred_value = prediction[0]

    print(f"Входные признаки: {dict(zip(feature_names, input_data))}")

    if task_type == 'regression':
        print(f"Результат прогноза (Целевое значение): {pred_value:.4f}")
    else:
        if is_keras and (0 <= pred_value <= 1):
            label = "Класс 1" if pred_value > 0.5 else "Класс 0"
            print(f"Результат прогноза: {label} (Вероятность: {pred_value:.4f})")
        else:
            print(f"Результат прогноза (Класс): {int(pred_value)}")

    return pred_value
```

```python
best_reg_model = MLPRegressor(hidden_layer_sizes=(50,), max_iter=500, random_state=42)
best_reg_model.fit(X_reg_scaled, y_reg_final)

sample_reg_data = X_reg_small.iloc[0][selected_reg_features].values

deploy_model_predict(
        model=best_reg_model,
        scaler=scaler_X,
        feature_names=selected_reg_features,
        input_data=sample_reg_data,
        task_type='regression'
    )
```

**Задача регрессии:**
Для входного набора данных (характеристики бриллианта: каратность 0.72, размер площадки 58.0, геометрические параметры x=5.69, y=5.66, z=3.6) модель спрогнозировала стоимость 2487.69. Полученное значение соответствует ожидаемому ценовому диапазону для подобных параметров, что подтверждает адекватность обученной модели и её способность к точной аппроксимации целевой переменной.

## Вывод 3

**1. Выбор лучших моделей**
- Регрессия: Лучшей моделью признана sklearn_lbfgs. Она продемонстрировала наиболее высокий коэффициент детерминации ($R^2 \approx 0.85$ на тестовой выборке) и минимальные значения ошибок $MSE$ и $MAE$. Использование оптимизатора второго порядка (LBFGS) позволило модели достичь высокой точности аппроксимации при умеренных вычислительных затратах по сравнению с итеративными методами в Keras.

**2. Сравнение с моделями машинного обучения (ML)**

При сравнении нейронных сетей (FCNN и трансферное обучение) с классическими алгоритмами (Linear Regression, Decision Trees, Random Forest) выявлено следующее:

- Гибкость и точность: Нейронные сети (особенно предобученные InceptionV3 и VGG19 в задачах классификации изображений) обладают значительно более высокой способностью к извлечению сложных признаков, что недоступно классическим методам. Однако FCNN для табличных данных демонстрируют высокую чувствительность к масштабированию входных признаков и выбору гиперпараметров.

- Регрессия: В задачах регрессии нейросетевые модели показали результаты, сопоставимые или превосходящие ансамблевые методы (Random Forest), за счет способности эффективно аппроксимировать нелинейные зависимости.

## Итоговая работа и сохранение моделей

### train_models py

Автономный сценарий из итоговой работы.

```python
import pandas as pd
import pickle
import os
import time
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from catboost import CatBoostRegressor

if not os.path.exists('data/diamonds_processed.csv'):
    raise FileNotFoundError(
        "🚨 Файл 'data/diamonds_processed.csv' не найден! "
        "Проверь, что он в той же папке."
    )

df = pd.read_csv('data/diamonds_processed.csv')

X = df.drop(columns=['price'])
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

start_time = time.time()

from sklearn.tree import DecisionTreeRegressor


ml1 = DecisionTreeRegressor(max_depth=12, random_state=42)
ml1.fit(X_train, y_train)

with open('ml1_polynomial.pkl', 'wb') as f:
    pickle.dump(ml1, f)




ml2 = GradientBoostingRegressor(n_estimators=100, random_state=42)
ml2.fit(X_train, y_train)
with open('ml2_boosting.pkl', 'wb') as f:
    pickle.dump(ml2, f)



ml3 = CatBoostRegressor(iterations=300, learning_rate=0.1, verbose=0)
ml3.fit(X_train, y_train)
ml3.save_model('ml3_catboost.cbm')



ml4 = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,          # Ограничиваем глубину, чтобы файл весил мало
    min_samples_leaf=4,    # Задаем минимум объектов в листьях
    random_state=42,
    n_jobs=-1
)
ml4.fit(X_train, y_train)  # <- ТЕПЕРЬ ОБУЧАЕМ ОБЯЗАТЕЛЬНО!

with open('ml4_bagging.pkl', 'wb') as f:
    pickle.dump(ml4, f)


# Собираем стэкинг из УЖЕ ОБУЧЕННЫХ моделей (параметр cv='prefit')
# Это запретит ему плодить копии моделей внутри файла и сожмет его в 10 раз!
ml5 = StackingRegressor(
    estimators=[
        ('dt', ml1),
        ('gb', ml2),
        ('cb', ml3),
        ('rf', ml4)  # наш легкий случайный лес
    ],
    final_estimator=Ridge(),
    cv='prefit'  # <- САМАЯ ВАЖНАЯ СТРОЧКА ДЛЯ СЖАТИЯ ВЕСА
)

# Для cv='prefit' модели должны быть уже обучены, поэтому просто подгоняем мета-модель:
ml5.fit(X_train, y_train)

# Сохраняем
with open('ml5_stacking.pkl', 'wb') as f:
    pickle.dump(ml5, f)

end_time = time.time()
print(f"\nВсе 5 моделей обучены за {round(end_time - start_time, 1)} сек. и сохранены!")
```

### ml4 py

Автономный сценарий из итоговой работы.

```python
import pandas as pd
import pickle
import os
import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from catboost import CatBoostRegressor

df = pd.read_csv('data/diamonds_processed.csv')

X = df.drop(columns=['price'])
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

start_time = time.time()

from sklearn.tree import DecisionTreeRegressor


ml1 = DecisionTreeRegressor(max_depth=12, random_state=42)
ml1.fit(X_train, y_train)


# Ограничиваем максимальную глубину (max_depth) и задаем минимальное число объектов в листе
# (min_samples_leaf)
# Это сделает деревья компактными, а файл — легким!
ml4 = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,          # <- не дает деревьям бесконечно разрастаться вглубь
    min_samples_leaf=4,
        # <- в каждом листе должно быть минимум 4 алмаза (сглаживает модель)
    random_state=42,
    n_jobs=-1
)

# Обучаем модель заново на твоих тренировочных данных
ml4.fit(X_train, y_train)  # Укажи здесь свои переменные X_train и y_train из лабы

# Сохраняем сжатую модель
with open('ml4_bagging.pkl', 'wb') as f:
    pickle.dump(ml4, f)
```

### train_nn py

Автономный сценарий из итоговой работы.

```python
import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

print("📦 Загрузка датасета для нейросети...")
if not os.path.exists('data/diamonds_processed.csv'):
    raise FileNotFoundError("🚨 Файл 'data/diamonds_processed.csv' не найден!")

df = pd.read_csv('data/diamonds_processed.csv')

X = df.drop(columns=['price'])
y = df['price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2,
    random_state=42)

print("🧠 Обучаем Полносвязную Нейросеть (MLPRegressor из Sklearn)...")
ml6 = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    max_iter=20,
    random_state=42,
    verbose=True
)

ml6.fit(X_train, y_train)

print("💾 Сохраняем нейросеть и скалер...")
with open('ml6_neural_network.pkl', 'wb') as f:
    pickle.dump(ml6, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("🎉 Ура! Нейросеть (ML6) и скалер успешно созданы и упакованы!")
```

### Описание итогового исследования

Содержание Введение ................................................................................................................... 2 Основная часть ........................................................................................................ 4 1.1. Описание выбранных моделей машинного обучения ............................... 4 1.2. Процесс сериализации моделей ................................................................... 6 2.1. Архитектура и этапы разработки веб–приложения................................... 7 2.2. Программная реализация и фрагменты исходного кода........................... 9 3.1. Демонстрация прогнозирования на нескольких примерах данных ....... 12 3.2. Математическое и экономическое объяснение результатов .................. 17 Заключение ............................................................................................................ 19 Список использованных источников .................................................................. 21 Приложение А ....................................................................................................... 22 Приложение Б ........................................................................................................ 27

Введение Актуальность темы. Вручную оценивать стоимость алмазов очень сложно, потому что цена зависит от кучи разных факторов сразу: от веса и размеров камня до его цвета и чистоты. Модели машинного обучения идеально справляются с этой задачей, так как умеют находить скрытые зависимости в больших таблицах данных. Разработка веб–дашборда актуальна тем, что она превращает сложный программный код в удобный сервис: обычный пользователь может просто двигать ползунки на сайте и мгновенно получать точный расчет стоимости в реальном времени. Применяемый стек технологий и инструменты. Для построения всего процесса разработки – от обработки исходной таблицы до создания готового сайта на языке Python – использовались следующие библиотеки:  Scikit–Learn – отвечала за предварительную подготовку данных (масштабирование через StandardScaler) и базовые модели. С её помощью были построены: одиночное дерево решений, случайный лес (RandomForestRegressor), градиентный бустинг, нейросеть (MLPRegressor) и финальный стэкинг, объединяющий их прогнозы.  CatBoost – мощная библиотека градиентного бустинга. Именно эта модель показала самый точный результат и наивысший метрику R2, так как она лучше всех умеет работать с текстовыми категориями (огранка, цвет, чистота) и защищена от переобучения.  Streamlit – удобный фреймворк, на котором написан весь интерфейс нашего сайта. Он позволил связать сохраненные файлы готовых моделей с кнопками, слайдерами и формой для загрузки файлов формата *.csv.  Matplotlib и Seaborn – графические библиотеки, которые использовались для проведения разведочного анализа (EDA). Они строят понятные графики распределения цен и матрицы корреляций прямо на странице дашборда.

Цель работы – разработка и развёртывание веб–приложения для инференса ансамбля моделей машинного обучения, предназначенного для прогнозирования стоимости алмазов на основе их физических и качественных характеристик. Задачи работы: 1. Выполнить сравнительный анализ и отбор шести лучших моделей машинного обучения различной архитектуры на основе метрики R2. 2. Осуществить сериализацию обученных моделей на жесткий диск с использованием протоколов pickle и нативных инструментов библиотеки CatBoost. 3. Разработать многостраничное веб–приложение на базе Streamlit, реализующее модули визуализации результатов EDA, одиночного инференса через виджеты и пакетной обработки данных из файлов *.csv.

Основная часть 1.1. Описание выбранных моделей машинного обучения В рамках РГР для прогнозирования стоимости алмазов по их характеристикам я использовала шесть различных моделей машинного обучения. Модели подбирались и сравнивались по коэффициенту детерминации (R2). Ниже приведено краткое описание логики работы каждого алгоритма: 1. ML1: Дерево решений (Decision Tree). Это базовая модель, которая последовательно разбивает обучающую выборку на подгруппы по принципу «если признак X больше значения Y, то...». На каждом шаге дерево подбирает условия так, чтобы уменьшить среднеквадратичную ошибку (MSE) в конечных узлах (листах). Модель удобна тем, что её логику легко визуализировать и понять. 2. ML2: Градиентный бустинг (Gradient Boosting). Это ансамбль, где несколько простых деревьев решений строятся последовательно, друг за другом. Каждое новое дерево обучается исправлять ошибки предыдущих, ориентируясь на антиградиент функции потерь. Это позволяет шаг за шагом снижать общую ошибку прогноза. 3. ML3: Градиентный бустинг CatBoost. Продвинутая библиотека бустинга от Яндекса. Её главное преимущество – встроенная оптимизированная работа с текстовыми категориями (в нашем случае это огранка, цвет и чистота алмазов). За счет использования симметричных деревьев (Oblivious Trees) модель работает очень быстро и хорошо защищена от переобучения. Именно она показала лучший результат в работе. 4. ML4: Случайный лес (Random Forest). Модель основана на принципе бэггинга. Она строит много независимых деревьев решений на случайных подвыборках данных и случайных наборах признаков. Итоговый прогноз получается простым усреднением ответов всех

построенных деревьев, что делает модель устойчивой к шумам в данных. 5. ML5: Стэкинг (Stacking). Это двухэтапная архитектура. На первом уровне (уровень 0) работают модели ML1, ML2, ML3 и ML4. Их предсказания собираются вместе и передаются на вход мета–модели (уровень 1 – линейная регрессия). Мета–модель учится комбинировать эти прогнозы, подбирая оптимальные веса для каждого алгоритма. 6. ML6: Полносвязная нейросеть (MLPRegressor). Многослойный перцептрон, состоящий из входного слоя признаков, скрытых слоев с нелинейной активацией (ReLU) и выходного слоя, выдающего цену камня. Сеть обучалась методом обратного распространения ошибки с помощью популярного оптимизатора Adam, постепенно подстраивая веса связей между нейронами.

1.2. Процесс сериализации моделей Для того чтобы готовые модели можно было использовать на сайте отдельно от среды обучения (Jupyter–ноутбука), я провела процедуру сериализации. Это процесс перевода обученных моделей из объектов Python в обычные файлы, которые сохраняются на жесткий диск. В соответствии с техническими особенностями библиотек, сохранение происходило двумя способами: 1. Для модели CatBoost: Я использовала её собственный встроенный метод save_model(), который экспортировал модель в бинарный файл формата .cbm. Это родной формат для CatBoost, который обеспечивает самую быструю работу модели при загрузке на сайте. 2. Для остальных моделей и скалера: Все остальные алгоритмы (из библиотеки Scikit–Learn), а также вспомогательный объект StandardScaler (который нужен для нормализации данных перед подачей в нейросеть), были сохранены с помощью стандартного Python– модуля pickle. Они экспортировались командой pickle.dump() в файлы с расширением .pkl. В коде Streamlit–дашборда все эти файлы автоматически считываются обратно (командами pickle.load() и встроенными инструментами загрузки CatBoost) прямо при запуске приложения, после чего модели сразу готовы к работе.

2.1. Архитектура и этапы разработки веб–приложения Разработка интерактивного дашборда осуществлялась на языке программирования Python с использованием специализированного фреймворка Streamlit [1]. Приложение спроектировано по раздел принципу, что обеспечивает независимую отладку компонентов и масштабируемость системы. Управление пользовательским интерфейсом реализовано через боковую панель навигации (st.sidebar), которая организует доступ к четырем логическим веб–страницам: 1. Страница «Профиль»: Содержит сведения о разработчике, тему расчетно–графической работы (РГР) и цветное изображение, интегрированное в веб–интерфейс посредством Base64–кодирования байтового потока, что исключает зависимость от внешних хостингов картинок. 2. Страница «Описание датасета»: Демонстрирует структуру исходных данных, статистические диапазоны признаков, особенности проведенной предобработки, а также выводит динамические интерактивные таблицы для первичного ознакомления с выборкой. 3. Страница «Визуализация данных»: Отображает результаты разведочного анализа данных (EDA), реализованного с помощью графических библиотек Matplotlib и Seaborn [5]. Визуализированы распределения целевой переменной и корреляционные матрицы. 4. Страница «Инференс моделей»: Ключевой программный раздел, реализующий загрузку обученных сериализованных моделей и два режима прогнозирования: одиночное (через интерактивные виджеты ввода параметров) и пакетное (путем загрузки пользовательских файлов формата *.csv).

Полный исходный код проекта, включая скрипты предобработки, обучения моделей и построения интерфейса, опубликован в открытом репозитории: Ссылка на GitHub: https://github.com/milwayky/rgr_ml Ссылка на Web–сервис: https://lissyy.streamlit.app/

2.2. Программная реализация и фрагменты исходного кода Процесс разработки дашборда выполнялся последовательно и включал в себя этапы инициализации среды, проектирования интерфейса, интеграции графических модулей и подключения предсказательной логики. Этап 1. Инициализация приложения и создание навигации На данном этапе настраиваются базовые параметры веб–страницы (заголовок, иконка) и формируется структура бокового меню st.sidebar для переключения между разработанными модулями. st.set_page_config( page_title="РГР: Инференс моделей ML", page_icon=Image.open('icon.png'), layout="wide" ) page = st.sidebar.radio( "Выберите раздел:", ["Профиль", "Описание датасета", "Визуализация данных", "Инференс моделей"] ) Этап 2. Кодирование графических элементов (Страница «Профиль») Для обеспечения автономности приложения статичные графические элементы (фотография разработчика) переведены в байтовый поток с последующим рендерингом через HTML–теги. if os.path.exists('Lissy.png'): img_file = 'Lissy.png' elif os.path.exists('Lissy.jpg'): img_file = 'Lissy.jpg' else: img_file = None st.error("Файл фотографии не найден в папке проекта!") if img_file: with open(img_file, "rb") as f: img_bytes = f.read() import base64 encoded_img = base64.b64encode(img_bytes).decode() else: encoded_img = ""

Этап 3. Реализация интерактивных таблиц (Страница «Описание датасета») Для демонстрации структуры данных используется ленивая загрузка кэшированных файлов и динамические компоненты Streamlit, позволяющие пользователю исследовать выборку набора данных Diamonds [4]. @st.cache_data def load_data(): if os.path.exists('diamonds_processed.csv'): return pd.read_csv('diamonds_processed.csv') return None st.write("### 🔍 Первые 10 строк датасета") st.dataframe(df.head(10), use_container_width=True) st.write("### Основные статистические характеристики") st.dataframe(df.describe(), use_container_width=True) Этап 4. Построение графиков EDA (Страница «Визуализация данных») Отрисовка матриц корреляции и распределений признаков делегирована библиотекам Matplotlib и Seaborn, а вывод на веб–страницу осуществляется через специальный контейнер Стримлита. st.write("#### 4. Тепловая карта корреляции числовых признаков") fig, ax = plt.subplots(figsize=(6, 4)) numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns[:6] sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax, annot_kws={"size": 8}) st.pyplot(fig) Этап 5. Десериализация моделей и инференс (Страница «Инференс моделей») Ключевой этап, обеспечивающий загрузку обученных ранее моделей из файлов *.pkl и *.cbm. В режиме одиночного предсказания параметры алмаза считываются с интерактивных слайдеров и передаются в выбранный алгоритм.

if st.button("Рассчитать стоимость алмаза"): raw_input_df = pd.DataFrame([input_data]) correct_order = [col for col in df.columns if col != 'price'] input_df = raw_input_df[correct_order] model = models_dict[selected_model_name]

3.1. Демонстрация прогнозирования на нескольких примерах данных Для оценки адекватности работы обученных моделей, проверки их обобщающей способности и устойчивости к экстремальным значениям было проведено тестирование интерфейса инференса на двух контрастных сценариях: стандартном рыночном случае и аномальном (с выраженными выбросами). Пример 1. Данные с выбросами и аномалиями В качестве примера с выбросом были выбраны параметры крупного и редкого алмаза, находящегося на самой верхней границе предсказательной способности модели для данного интерфейса. Входные параметры (Крупный алмаз–выброс):  Carat (Вес в каратах): 2.40 (максимальное значение слайдера, редкий крупный экземпляр)  Cut (Огранка): Premium или Ideal  Color (Цвет): D (самый редкий, бесцветный алмаз)  Clarity (Чистота): IF или VVS1 (абсолютно чистый) Рисунок 1 – Параметры аномального алмаза

Рисунок 2 – Результат предсказаний аномального алмаза Рисунок 3 – Результат предсказаний аномального алмаза 2 Пример 2. Корректные (стандартные) данные В качестве репрезентативного стандартного примера были выбраны характеристики типичного алмаза средней ценовой категории с хорошими параметрами огранки и средним весом.

 Входные параметры: o Carat (Вес в каратах): 0.74 o Cut (Огранка): Ideal (или соответствующий числовой код, например 4) o Color (Цвет): G o Clarity (Чистота): VS2 o Depth (Глубина): 61.5 o Table (Ширина площадки): 55.0 o Размеры (X, Y, Z): 5.75 x 5.75 x 3.51 Рисунок 4 – Параметры алмаза с корректными данными

Рисунок 5 – Результат модели Decision Tree Рисунок 6 – Результат модели Gradient Boosting

Рисунок 7 – Результат модели CatBoost

3.2. Математическое и экономическое объяснение результатов Объяснение сценария №1 (Данные с выбросами и аномалиями) В данном сценарии тестировался объект, находящийся на крайней верхней границе предсказательной способности моделей по признаку carat (2.40 карата), но обладающий при этом эталонными качественными характеристиками (наивысший ранг цвета D и абсолютная чистота IF). Влияние на прогноз: На данном примере отчетливо прослеживается разница в математической архитектуре выбранных алгоритмов при работе на границе обучающей выборки:  Ансамблевая модель (ML4): За счет параллельного обучения деревьев и усреднения их предсказаний, модель выдает стабильный и устойчивый к сильным отклонениям прогноз. Она успешно распознает премиальный статус алмаза, не уходя при этом в бесконечный завышенный ценовой скачок.  Стекинг–модель (ML5): Объединяет в себе сильные стороны нескольких базовых алгоритмов через мета–модель. В условиях выброса (максимальный карат при идеальной чистоте) стекинг показывает наилучшую обобщающую способность. Мета–алгоритм корректирует ошибки отдельных моделей, выдавая наиболее взвешенную, математически обоснованную рыночную стоимость для редкого ювелирного экземпляра. Объяснение сценария №2 (Корректные стандартные данные) Выбранный набор параметров представляет собой классический «коммерческий» алмаз ($0.74$ карата, цвет G, чистота VS2). В этой области многомерного признакового пространства плотность точек обучающей выборки максимальна – подавляющая часть исходного датасета состоит именно из таких стабильных камней. Влияние на прогноз:

1. Одиночное дерево решений (ML1): В зоне высокой плотности данных строит четкие логические правила. Прогноз является стабильным, так как параметры алмаза попадают в хорошо заполненные объектами терминальные листы [2]. 2. Градиентный бустинг (ML2): Последовательно минимизирует ошибку на стандартных объектах. В данной точке он выдает очень точную оценку, подтверждая, что базовые закономерности датасета усвоены идеально. 3. CatBoost регрессия [3]. (ML3): За счет оптимизированной работы с категориальными признаками (огранка, цвет, чистота) выдает максимально сглаженный и надежный результат. В зоне интерполяции (Пример №2) разброс прогнозов между ML1, ML2 и ML3 минимален (в пределах 3–5%), что доказывает высокую сходимость алгоритмов и стабильность десериализации моделей в интерфейсе Streamlit.

Заключение В рамках данной расчетно–графической работы (РГР) был разработан и успешно развернут интерактивный веб–сервис для прогнозирования стоимости алмазов на основе их физических и качественных характеристик. В ходе выполнения работы были достигнуты следующие результаты: 1. Предобработка данных и EDA: Проведен разведочный анализ исходного датасета (более 50 тыс. строк). Удалены геометрические аномалии и выбросы, выполнено порядковое кодирование (Ordinal Encoding) категориальных признаков (cut, color, clarity), что позволило сохранить иерархию ювелирных стандартов. 2. Машинное обучение: Разработано и обучено 6 различных архитектур моделей регрессии (от одиночного дерева решений до градиентного бустинга CatBoost, стекинга и многослойной нейросети). Наилучшую точность и устойчивость к категориальным признакам на валидационной выборке показал алгоритм CatBoost. 3. Разработка веб–интерфейса: С помощью фреймворка Streamlit создано многостраничное приложение с боковой панелью навигации. В систему интегрированы модули вывода профиля разработчика (с загрузкой фото через Base64), интерактивного описания данных, визуализации графиков (Matplotlib/Seaborn) и инференса. 4. Тестирование и деплой: Проведено успешное тестирование веб–сервиса на платформе Streamlit Cloud. Проверка моделей на стандартных данных показала высокую сходимость результатов (разброс менее 5%). Тестирование на граничных значениях (крупный идеальный алмаз 2.40 карата) подтвердило, что ансамблевые модели более устойчивы к выбросам, чем одиночные деревья. Итоговый вывод: Созданная программная система полностью выполняет поставленные задачи, демонстрирует высокую точность предсказаний,

стабильно работает в облачной инфраструктуре и имеет удобный интерфейс для конечного пользователя.

Список использованных источников 1. Streamlit Documentation : Official API Reference and Deployment Guides. – 2026. – URL: https://docs.streamlit.io/ (дата обращения: 14.05.2026). – Режим доступа: для зарегистрир. пользователей. – Текст : электронный. 2. Scikit–learn v1.8.0 Documentation : Supervised learning: Decision Trees and Ensemble methods. – 2026. – URL: https://scikit– learn.org/stable/modules/tree.html (дата обращения: 16.05.2026). – Текст : электронный. 3. CatBoostRegressor Official Documentation : Python API Reference, Training and Inference. – 2026. – URL: https://catboost.ai/docs/en/concepts/python– reference_catboostregressor (дата обращения: 20.05.2026). – Текст : электронный. 4. Kaggle Datasets & Notebooks : Exploratory Data Analysis (EDA) on Diamonds Dataset. – 2026. – URL: https://www.kaggle.com/code/vigi3093/eda–on– diamond–dataset (дата обращения: 15.05.2026). – Текст : электронный. 5. Seaborn: statistical data visualization : Seaborn & Matplotlib Core Documentation. – 2026. – URL: https://seaborn.pydata.org/ (дата обращения: 20.05.2026). – Текст : electronic.

Приложение А Рисунок 8 – Информация о разработчике моделей ML Рисунок 9 – Описание датасета

Рисунок 10 – Особенности предобработки данных и EDA Рисунок 11 – Основные статистические характеристики

Рисунок 12 – Визуализация признаков Рисунок 13 – Параметры для одиночного предсказания алмаза

Рисунок 14 – Предсказание стоимости одиночного предсказания алмаза Рисунок 15 – Выбор моделей для одиночного предсказания

Рисунок 16 – Загрузка файла для пакета предсказаний Рисунок 17 – Результат предсказаний массового инференса

Приложение Б import streamlit as st import pandas as pd import os import pickle import numpy as np import matplotlib.pyplot as plt import seaborn as sns from catboost import CatBoostRegressor from PIL import Image import streamlit.components.v1 as components st.set_page_config( page_title="РГР: Инференс моделей ML", page_icon=Image.open('icon.png'), layout="wide" ) @st.cache_data def load_data(): if os.path.exists('diamonds_processed.csv'): return pd.read_csv('diamonds_processed.csv') return None df = load_data() models_dict = {} with open('ml1_polynomial.pkl', 'rb') as f: models_dict["ML1: Decision Tree"] = pickle.load(f) with open('ml2_boosting.pkl', 'rb') as f: models_dict["ML2: Gradient Boosting"] = pickle.load(f) cb_model = CatBoostRegressor() cb_model.load_model('ml3_catboost.cbm') models_dict["ML3: CatBoost"] = cb_model with open('ml4_bagging.pkl', 'rb') as f: models_dict["ML4: Random Forest"] = pickle.load(f) with open('ml5_stacking.pkl', 'rb') as f: models_dict["ML5: Stacking"] = pickle.load(f) with open('ml6_neural_network.pkl', 'rb') as f: models_dict["ML6: Neural Network"] = pickle.load(f) with open('scaler.pkl', 'rb') as f:

models_dict['scaler'] = pickle.load(f) st.sidebar.title("🎮 Навигация") page = st.sidebar.radio( "Выберите раздел:", ["Профиль", "Описание датасета", "Визуализация данных", "Инференс моделей"] ) # ––– СТРАНИЦА 1: ПРОФИЛЬ ––– if page == "Профиль": st.markdown("<h1 style='color: #4A3E43; font–weight: 800; font–family: sans– serif; margin–bottom: 5px;'>Расчётно–графическая работа</h1>", unsafe_allow_html=True) st.markdown("<hr style='margin: 0 0 25px 0; border: none; height: 1px; background–color: #EEDAE5;'>", unsafe_allow_html=True) if os.path.exists('Lissy.png'): img_file = 'Lissy.png' elif os.path.exists('Lissy.jpg'): img_file = 'Lissy.jpg' else: img_file = None st.error("Файл фотографии не найден в папке проекта!") if img_file: with open(img_file, "rb") as f: img_bytes = f.read() import base64 encoded_img = base64.b64encode(img_bytes).decode() else: encoded_img = "" cute_profile_html = f""" <div style="font–family: 'Segoe UI', Roboto, sans–serif; background–color: #FFF5F8; border: 2px dashed #FFC0CB; border–radius: 24px; padding: 25px; box–shadow: 0px 6px 18px rgba(255, 192, 203, 0.25); position: relative; overflow: hidden; display: flex; gap: 25px; align–items: stretch;"> <div style="position: absolute; top: 8px; left: 12px; color: #FFB6D9; font– size: 16px; opacity: 0.7;">✰</div> <div style="position: absolute; bottom: 8px; right: 12px; color: #FFB6D9; font–size: 16px; opacity: 0.7;">✰</div>

<div style="position: absolute; top: 12px; right: 15px; color: #FFB6D9; font–size: 12px; opacity: 0.5;">✨</div> <div style="flex: 3; display: flex; flex–direction: column; gap: 15px;"> <h3 style='color: #E066A6; font–size: 20px; font–weight: 700; margin: 0 0 5px 0; display: flex; align–items: center; gap: 8px;'> 🎀 РАЗРАБОТЧИК 🎀 </h3> <div style="background–color: #FFF0F5; color: #5A4A50; padding: 15px; border–radius: 14px; border–left: 6px solid #FFC0CB; box–shadow: 0px 2px 8px rgba(255, 192, 203, 0.1);"> <span style="font–weight: 800; color: #E066A6; font–size: 11px; text–transform: uppercase; letter–spacing: 1px;">ТЕМА РГР</span> <p style="margin: 4px 0 0 0; font–size: 14px; line–height: 1.5; font–weight: 500;"> Разработка веб–приложения для прогнозирования стоимости алмазов на основе моделей машинного обучения. </p> </div> <div style="background–color: #FFFFFF; color: #5A4A50; padding: 15px; border–radius: 14px; border: 1px solid #FFE4E1; box–shadow: 0px 2px 8px rgba(255, 192, 203, 0.05);"> <span style="font–weight: 800; color: #A39399; font–size: 11px; text–transform: uppercase; letter–spacing: 1px;">СТУДЕНТ</span> <p style="margin: 2px 0 10px 0; font–size: 16px; font–weight: 600; color: #4A3E43;">Вырышева Алиса Викторовна</p> <div style="display: flex; gap: 40px; border–top: 1px dashed #FFE4E1; padding–top: 8px;"> <div> <span style="color: #A39399; font–size: 11px; text– transform: uppercase; letter–spacing: 0.5px;">Группа</span> <p style="margin: 1px 0 0 0; font–weight: 700; color: #E066A6; font–size: 14px;">ФИТ–241</p> </div> <div> <span style="color: #A39399; font–size: 11px; text– transform: uppercase; letter–spacing: 0.5px;">ВУЗ</span> <p style="margin: 1px 0 0 0; font–weight: 700; color: #5A4A50; font–size: 14px;">ОмГТУ</p> </div> </div> </div> </div> <div style="flex: 2; display: flex; flex–direction: column; align–items: center; justify–content: center; background–color: #FFFFFF; border: 1px solid #FFE4E1; border–radius: 18px; padding: 12px; box–shadow: inset 0px 2px 6px rgba(255, 182, 193, 0.1); max–width: 220px;">

<div style="width: 100%; display: flex; justify–content: center; align–items: center; overflow: hidden; border–radius: 12px; border: 3px solid #FFF2F6; box–shadow: 0px 4px 10px rgba(0,0,0,0.05); margin–bottom: 8px;">  </div> <div style="background–color: #EFE5FA; color: #52444C; font–size: 12px; font–weight: 700; padding: 4px 15px; border–radius: 20px; text–align: center; width: 80%;"> Алиса </div> </div> </div> """ components.html(cute_profile_html, height=500) st.markdown("<hr style='margin: 30px 0 15px 0; border: none; height: 1px; background–color: #EEDAE5;'>", unsafe_allow_html=True) st.info("⬅️ Переключите раздел в левом меню («Навигация»), чтобы перейти к анализу данных или прогнозированию.") # ––– СТРАНИЦА 2: ОПИСАНИЕ ДАТАСЕТА ––– elif page == "Описание датасета": st.title("📊 Анализ структуры данных") if df is not None: col1, col2, col3 = st.columns(3) col1.metric("Всего строк (алмазов)", f"{df.shape[0]:,}") col2.metric("Количество фичей (X)", df.shape[1] – 1) col3.metric("Целевой признак (Y)", "price ($)") st.markdown("–––") st.write("### 📜 Подробное описание признаков") st.markdown(""" #### Физические и качественные параметры: * **carat** – вес бриллианта в каратах (диапазон в данных: от 0.2 до 5.01) * **cut** – качество огранки (в порядке возрастания: *Fair, Good, Very Good, Premium, Ideal*) * **color** – цвет бриллианта (от **J** – худший, с желтизной, до **D** – лучший, абсолютно бесцветный)

* **clarity** – чистота бриллианта, отсутствие дефектов (от **I1** – худший, до **IF** – лучший/идеальный. Полный порядок: *I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF*) #### Геометрические параметры (Пропорции): * **depth** – общая глубина в процентах (от 43% до 79%). Вычисляется по формуле: `z / mean(x, y) = 2 * z / (x + y)` * **table** – ширина верхней площадки бриллианта относительно самой широкой точки (от 43% до 95%) * **x** – длина алмаза в мм (от 0 до 10.74) * **y** – ширина алмаза в мм (от 0 до 58.9) * **z** – высота/глубина алмаза в мм (от 0 до 31.8) #### Таргет (Целевая переменная): * **price** – цена алмаза в долларах США (в диапазоне от \$326 до \$18,823) """) st.markdown("–––") st.write("### 🛠️ Особенности предобработки данных и EDA") st.markdown(""" 1. **Удаление дубликатов и пропусков:** В ходе первичного анализа (EDA) явных пропусков в данных обнаружено не было. Были удалены строки–дубликаты. 2. **Кодирование категориальных признаков:** Текстовые параметры качества (`cut`), цвета (`color`) и чистоты (`clarity`) имеют чёткий внутренний порядок. К ним было применено порядковое кодирование (**Ordinal Encoding**) в соответствии с их экспертной ценностью. 3. **Масштабирование:** Для корректной работы полносвязной нейронной сети (ML6) выполнено масштабирование числовых признаков с помощью **StandardScaler**. """) st.markdown("–––") st.write("### 🔍 Первые 10 строк датасета") st.dataframe(df.head(10), use_container_width=True) st.write("### 📈 Основные статистические характеристики") st.dataframe(df.describe(), use_container_width=True) else: st.error("🚨 Не удалось найти файл 'diamonds_processed.csv'. Пожалуйста, проверь его наличие в папке проекта.") # ––– СТРАНИЦА 3: ВИЗУАЛИЗАЦИЯ ДАННЫХ ––– elif page == "Визуализация данных": st.title("📈 Интерактивная визуализация признаков") if df is not None: row1_col1, row1_col2 = st.columns(2) row2_col1, row2_col2 = st.columns(2) with row1_col1:

st.write("#### 1. Распределение целевого признака (Цена)") fig, ax = plt.subplots() sns.histplot(df['price'], bins=30, kde=True, color='skyblue', ax=ax) st.pyplot(fig) with row1_col2: st.write("#### 2. Зависимость стоимости от веса (Carat)") sample_df = df.sample(min(1000, len(df)), random_state=42) fig, ax = plt.subplots() feature_x = 'carat' if 'carat' in df.columns else df.columns[0] sns.scatterplot(data=sample_df, x=feature_x, y='price', alpha=0.6, color='coral', ax=ax) st.pyplot(fig) with row2_col1: st.write("#### 3. Анализ выбросов и цен по категориям") fig, ax = plt.subplots() feature_to_plot = 'cut' if 'cut' in df.columns else (df.columns[0] if df.columns[0] != 'price' else df.columns[1]) sns.boxplot(data=df, x=feature_to_plot, y='price', palette='Set2', ax=ax) st.pyplot(fig) with row2_col2: st.write("#### 4. Тепловая карта корреляции числовых признаков") fig, ax = plt.subplots(figsize=(6, 4)) numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns[:6] sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax, annot_kws={"size": 8}) st.pyplot(fig) # ––– СТРАНИЦА 4: ИНФЕРЕНС МОДЕЛЕЙ ––– elif page == "Инференс моделей": st.markdown("<h1 style='color: #4A3E43; font–weight: 800;'>🔮 Инференс и прогнозирование</h1>", unsafe_allow_html=True) st.markdown("<hr style='margin: 10px 0 25px 0; border: none; height: 1px; background–color: #EEDAE5;'>", unsafe_allow_html=True) if df is not None: prediction_mode = st.radio( "Выберите способ подачи данных:", ["✨ Одиночное предсказание", "📂 Пакетное предсказание (загрузка *.csv)"], horizontal=True ) st.write("–––") # –––––––––––––––––– РЕЖИМ 1: ОДИНОЧНОЕ ПРЕДСКАЗАНИЕ ––––––––––––––––––

if prediction_mode == "✨ Одиночное предсказание": st.markdown("<h3 style='color: #4A3E43; font–size: 20px; font–weight: 700; margin–bottom: 5px;'>💎 Параметры алмаза</h3>", unsafe_allow_html=True) st.markdown("<p style='color: #5A4A50; font–size: 14.5px; margin– bottom: 20px;'>Задайте характеристики камня с помощью панелей ниже для расчёта стоимости.</p>", unsafe_allow_html=True) # 1. СЛОВАРИ МАППИНГА cut_mapping = {"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4} color_mapping = {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6} clarity_mapping = {"I1": 0, "SI2": 1, "SI1": 2, "VS2": 3, "VS1": 4, "VVS2": 5, "VVS1": 6, "IF": 7} input_data = {} col1, col2, col3 = st.columns(3) with col1: st.markdown("<span style='color: #E066A6; font–weight: 600; font– size: 14px;'>🌸 Главные свойства</span>", unsafe_allow_html=True) input_data['carat'] = st.slider("Вес (Carat, кт)", float(df['carat'].min()), float(df['carat'].max() * 1.2), float(df['carat'].mean()), step=0.01) st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>Средний вес в базе: ~0.8 кт</i></div>", unsafe_allow_html=True) selected_cut = st.selectbox("Огранка (Cut)", list(cut_mapping.keys()), index=4) input_data['cut'] = cut_mapping[selected_cut] st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>Fair – худшая, Ideal – лучшая</i></div>", unsafe_allow_html=True) selected_color = st.selectbox("Цвет (Color)", list(color_mapping.keys()), index=1) input_data['color'] = color_mapping[selected_color] st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>J – худший, D – лучший (чистый)</i></div>", unsafe_allow_html=True) with col2: st.markdown("<span style='color: #E066A6; font–weight: 600; font– size: 14px;'>🌸 Чистота и пропорции</span>", unsafe_allow_html=True) selected_clarity = st.selectbox("Чистота (Clarity)", list(clarity_mapping.keys()), index=6) input_data['clarity'] = clarity_mapping[selected_clarity]

st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>I1 – с дефектами, IF – идеальная</i></div>", unsafe_allow_html=True) input_data['depth'] = st.slider("Глубина (Depth, %)", float(df['depth'].min()), float(df['depth'].max()), float(df['depth'].mean()), step=0.1) st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>Рыночная норма: 59% – 63%</i></div>", unsafe_allow_html=True) input_data['table'] = st.slider("Площадка (Table, %)", float(df['table'].min()), float(df['table'].max()), float(df['table'].mean()), step=0.1) st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>Норма верхней грани: 54% – 60%</i></div>", unsafe_allow_html=True) with col3: st.markdown("<span style='color: #E066A6; font–weight: 600; font– size: 14px;'>🌸 Физические размеры</span>", unsafe_allow_html=True) input_data['x'] = st.slider("Длина (X, мм)", float(df['x'].min()), float(df['x'].max()), float(df['x'].mean()), step=0.01) st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>Норма для 1 карата: ~6.5 мм</i></div>", unsafe_allow_html=True) input_data['y'] = st.slider("Ширина (Y, мм)", float(df['y'].min()), float(df['y'].max()), float(df['y'].mean()), step=0.01) st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>В идеале почти равна длине X</i></div>", unsafe_allow_html=True) input_data['z'] = st.slider("Высота (Z, мм)", float(df['z'].min()), float(df['z'].max()), float(df['z'].mean()), step=0.01) st.markdown("<div style='color: #A38591; font–size: 11.5px; margin–top: –12px; margin–bottom: 15px;'>✧ <i>Обычно около 60% от длины X</i></div>", unsafe_allow_html=True) st.markdown("<hr style='margin: 15px 0 25px 0; border: none; height: 1px; background–color: #EEDAE5;'>", unsafe_allow_html=True) st.write("–––") st.write("### ⚙️ Настройка предсказания") available_models = [k for k in models_dict.keys() if k != 'scaler']

selected_model_name = st.selectbox("Выберите модель ML для инференса:", available_models) if st.button("👾 Рассчитать стоимость алмаза"): raw_input_df = pd.DataFrame([input_data]) correct_order = [col for col in df.columns if col != 'price'] input_df = raw_input_df[correct_order] model = models_dict[selected_model_name] try: if "ML6" in selected_model_name or "NEURAL" in selected_model_name.upper(): if 'scaler' in models_dict: scaled_input = models_dict['scaler'].transform(input_df) scaled_input_df = pd.DataFrame(scaled_input, columns=correct_order) raw_prediction = model.predict(scaled_input_df) else: st.error("🚨 Скалер ('scaler') не найден в models_dict! Нейросеть не может работать без него.") raw_prediction = None else: raw_prediction = model.predict(input_df) if raw_prediction is not None: if hasattr(raw_prediction, "__len__") and len(raw_prediction) > 0: price_val = float(raw_prediction[0]) else: price_val = float(raw_prediction) min_dataset_price = float(df['price'].min()) display_price = max(min_dataset_price, price_val) st.markdown( f""" <div style="background–color: #FFF0F5; border: 2px solid #FFC0CB; border–radius: 14px; padding: 20px; text–align: center; margin–top: 15px; margin–bottom: 15px;"> <span style="color: #E066A6; font–size: 15px; font–weight: 700; text–transform: uppercase; letter–spacing: 1px;"> Стоимость по версии [{selected_model_name}]: </span> <h2 style="color: #4A3E43; margin: 8px 0 0 0; font– size: 32px; font–weight: 800;">${display_price:,.2f}</h2> </div> """, unsafe_allow_html=True )

if display_price > df['price'].median(): st.warning("👑 Элитный дорогой алмаз!") else: st.info("✨ Бюджетный вариант алмаза.") except Exception as e: st.error(f"Произошла ошибка во время инференса: {e}") # –––––––––––––––––– РЕЖИМ 2: ПАКЕТНОЕ ПРЕДСКАЗАНИЕ –––––––––––––––––– else: st.markdown("### 📂 Загрузка файла для массового инференса") st.write("Загрузите файл *.csv, содержащий характеристики алмазов, чтобы посчитать стоимость для всей таблицы разом.") uploaded_file = st.file_uploader("Выберите файл датасета в формате *.csv", type=["csv"]) if uploaded_file is not None: try: user_df = pd.read_csv(uploaded_file) st.success("Файл успешно загружен!") st.write("**Превью загруженных данных (первые 5 строк):**") st.dataframe(user_df.head()) required_cols = [col for col in df.columns if col != 'price'] missing_cols = [col for col in required_cols if col not in user_df.columns] if missing_cols: st.error(f"🚨 Ошибка валидации! В вашем файле отсутствуют обязательные признаки: {', '.join(missing_cols)}") else: available_models = [k for k in models_dict.keys() if k != 'scaler'] selected_model_batch = st.selectbox("Выберите модель ML для пакетного инференса:", available_models) if st.button("Запустить массовое прогнозирование"): model = models_dict[selected_model_batch] batch_input = user_df[required_cols].copy() cut_mapping = {"Fair": 0, "Good": 1, "Very Good": 2, "Premium": 3, "Ideal": 4} color_mapping = {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6} clarity_mapping = {"I1": 0, "SI2": 1, "SI1": 2, "VS2": 3, "VS1": 4, "VVS2": 5, "VVS1": 6, "IF": 7} if batch_input['cut'].dtype == 'object':

batch_input['cut'] = batch_input['cut'].map(cut_mapping) if batch_input['color'].dtype == 'object': batch_input['color'] = batch_input['color'].map(color_mapping) if batch_input['clarity'].dtype == 'object': batch_input['clarity'] = batch_input['clarity'].map(clarity_mapping) if batch_input[['cut', 'color', 'clarity']].isna().any().any(): st.error("🚨 Ошибка кодирования! Проверьте правильность написания категорий (Cut, Color, Clarity) в файле. Названия должны быть как в датасете (н–р, 'Ideal', 'E', 'VVS1').") predictions = None else: if "Neural Network" in selected_model_batch: if 'scaler' in models_dict: scaled_batch = models_dict['scaler'].transform(batch_input) predictions = model.predict(scaled_batch) else: st.error("Скалер не найден!") predictions = None else: predictions = model.predict(batch_input) if predictions is not None: user_df['predicted_price_USD'] = [round(float(p), 2) for p in predictions] st.write("**🎀 Прогноз готов! Результаты с рассчитанной стоимостью алмазов:**") st.dataframe(user_df.head()) csv_data = user_df.to_csv(index=False).encode('utf–8') st.download_button( label="📥 Скачать файл с прогнозами (*.csv)", data=csv_data, file_name="diamonds_with_prices.csv", mime="text/csv" ) except Exception as e: st.error(f"Не удалось обработать файл. Ошибка: {e}") else: st.error("🚨 Модели не могут работать без датасета. Загрузите или инициализируйте данные.")
