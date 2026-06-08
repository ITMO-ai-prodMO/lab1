from ConstructiveNumber import ConstructiveNumber


print(" Создание из границ ")

x = ConstructiveNumber(1, 2)
y = ConstructiveNumber(3, 4)

print("x =", x)
print("y =", y)

print()


print(" Арифметические операции ")

print("x + y =", x + y)
print("x - y =", x - y)
print("x * y =", x * y)
print("x / y =", x / y)

print()


print("Операции с обычными числами")

print("x + 5 =", x + 5)
print("x - 1 =", x - 1)
print("x * 2 =", x * 2)
print("x / 2 =", x / 2)

print()


print(" Создание из (x, epsilon) ")

z = ConstructiveNumber((10, 0.1))

print("z =", z)

print()

print("Получение значения через alpha ")

print("alpha = 0   :", z.value(0))
print("alpha = 0.5 :", z.value(0.5))
print("alpha = 1   :", z.value(1))

print()


print(" Размер интервала")

print("epsilon =", z.epsilon())

print()


print("Сравнение ")

print("x < y =", x < y)
print("x > y =", x > y)
print("x == y =", x == y)

print()


print(" Интервальная арифметика ")

a = ConstructiveNumber(-2, 3)
b = ConstructiveNumber(-1, 4)

print("a =", a)
print("b =", b)

print("a * b =", a * b)

print()


print("Тест завершен")