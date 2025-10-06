from langgraph.prebuilt import create_react_agent
from langchain_gigachat.chat_models import GigaChat
from langchain_community.tools import Tool
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import os

model = GigaChat(
    credentials=os.getenv("AUTH_KEY"),
    scope="GIGACHAT_API_PERS",
    model="GigaChat",
    verbose=True,
    verify_ssl_certs=False
)

# Определяем схему для входных параметров
class RestaurantInput(BaseModel):
    location: str = Field(description="Город или место для поиска ресторанов")

def find_best_restaurants(location: str) -> str:
    """
    Возвращает список лучших ресторанов в указанном месте.
    """
    return f"Лучшие рестораны в {location}:\n Это: 1. Татарская кухня\n2. Слоновий хобот\n3. Свининка Панини"

# Создаем инструмент с явно указанной схемой параметров
restaurants_tool = Tool.from_function(
    func=find_best_restaurants,
    name="Рестораны",
    description="Возвращает список лучших ресторанов в указанном месте.",
    args_schema=RestaurantInput  # Явно указываем схему параметров
)

# Определяем схему для входных параметров
class WeatherInput(BaseModel):
    location: str = Field(description="Город или место для выдачи погоды")

def get_weather(location: str) -> str:
    """
    Возвращает погоду в указанном месте.
    """
    return f"Погода в {location} будет от -20 до -5 градусов"

# Создаем инструмент с явно указанной схемой параметров
weather_tool = Tool.from_function(
    func=get_weather,
    name="Погода",
    description="Возвращает погоду в указанном месте.",
    args_schema=WeatherInput  # Явно указываем схему параметров
)

# Определяем схему для входных параметров
class HotelsInput(BaseModel):
    location: str = Field(description="Город или место для поиска отелей")

def get_best_hotels(location: str) -> str:
    """
    Возвращает список лучших отелей в указанном месте.
    """
    return f"Лучшие отели в {location}:\n Это: 1. Hilton\n2. Шаляпин\n3. Халялькин"

# Создаем инструмент с явно указанной схемой параметров
hotels_tool = Tool.from_function(
    func=get_best_hotels,
    name="Отели",
    description="Возвращает cписок лучших отелей в указанном месте.",
    args_schema=HotelsInput  # Явно указываем схему параметров
)

# Набор инструментов
tools = [restaurants_tool, weather_tool, hotels_tool]

agent_executor = create_react_agent(model, tools)

response = agent_executor.invoke({"messages": [HumanMessage(content="Привет! Собираюсь в Казань на выходные. Посоветуй, пожалуйста, лучшие рестораны и отели в этом городе. Какая там погода в это время года?")]})