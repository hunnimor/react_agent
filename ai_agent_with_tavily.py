from langgraph.prebuilt import create_react_agent
from langchain_gigachat.chat_models import GigaChat
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
import os

# Инициализация модели GigaChat
model = GigaChat(
    credentials=os.getenv("AUTH_KEY"),
    scope="GIGACHAT_API_PERS",
    model="GigaChat",
    verbose=True,
    verify_ssl_certs=False
)

# Инициализация Tavily Search
tavily_tool = TavilySearchResults(
    max_results=3,
    search_depth="advanced"
)

# Функция для поиска ресторанов через Tavily
def find_best_restaurants(location: str) -> str:
    """
    Возвращает список лучших ресторанов в указанном месте используя Tavily Search.
    """
    query = f"лучшие рестораны в {location} отзывы рейтинг рекомендации"
    results = tavily_tool.invoke({"query": query})
    
    if not results:
        return f"Не удалось найти информацию о ресторанах в {location}"
    
    response = f"Лучшие рестораны в {location} по данным поиска:\n"
    for i, result in enumerate(results, 1):
        title = result.get('title', 'Без названия')
        content = result.get('content', 'Описание отсутствует')
        # Обрезаем длинный контент
        if len(content) > 150:
            content = content[:150] + "..."
        response += f"{i}. {title}: {content}\n"
    
    return response

# Функция для получения погоды через Tavily
def get_weather(location: str) -> str:
    """
    Возвращает погоду в указанном месте используя Tavily Search.
    """
    query = f"погода в {location} сегодня текущая температура прогноз"
    results = tavily_tool.invoke({"query": query})
    
    if not results:
        return f"Не удалось найти информацию о погоде в {location}"
    
    response = f"Погода в {location}:\n"
    for i, result in enumerate(results, 1):
        title = result.get('title', 'Без названия')
        content = result.get('content', 'Описание отсутствует')
        if len(content) > 200:
            content = content[:200] + "..."
        response += f"{i}. {title}: {content}\n"
    
    return response

# Функция для поиска отелей через Tavily
def get_best_hotels(location: str) -> str:
    """
    Возвращает список лучших отелей в указанном месте используя Tavily Search.
    """
    query = f"лучшие отели в {location} отзывы рейтинг бронирование"
    results = tavily_tool.invoke({"query": query})
    
    if not results:
        return f"Не удалось найти информацию об отелях в {location}"
    
    response = f"Лучшие отели в {location} по данным поиска:\n"
    for i, result in enumerate(results, 1):
        title = result.get('title', 'Без названия')
        content = result.get('content', 'Описание отсутствует')
        if len(content) > 150:
            content = content[:150] + "..."
        response += f"{i}. {title}: {content}\n"
    
    return response

# Схемы для входных параметров
class RestaurantInput(BaseModel):
    location: str = Field(description="Город или место для поиска ресторанов")

class WeatherInput(BaseModel):
    location: str = Field(description="Город или место для выдачи погоды")

class HotelsInput(BaseModel):
    location: str = Field(description="Город или место для поиска отелей")

# Создаем инструменты с Tavily
from langchain_community.tools import Tool

restaurants_tool = Tool.from_function(
    func=find_best_restaurants,
    name="Рестораны",
    description="Ищет лучшие рестораны в указанном месте используя актуальные данные из интернета.",
    args_schema=RestaurantInput
)

weather_tool = Tool.from_function(
    func=get_weather,
    name="Погода",
    description="Ищет текущую погоду и прогноз в указанном месте используя актуальные данные.",
    args_schema=WeatherInput
)

hotels_tool = Tool.from_function(
    func=get_best_hotels,
    name="Отели",
    description="Ищет лучшие отели в указанном месте используя актуальные данные из интернета.",
    args_schema=HotelsInput
)

# Набор инструментов
tools = [restaurants_tool, weather_tool, hotels_tool]

# Создаем агента
agent_executor = create_react_agent(model, tools)

# Тестируем запрос
response = agent_executor.invoke({
    "messages": [HumanMessage(
        content="Привет! Собираюсь в Казань на выходные. Посоветуй, пожалуйста, лучшие рестораны и отели в этом городе. Какая там погода в это время года?"
    )]
})