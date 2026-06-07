from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.sql import func
from database.connection import Base

class Inventory(Base):
    __tablename__ = "inventory"
    id = Column(Integer, primary_key=True, index=True)
    ingredient_name = Column(String(255), unique=True, index=True)
    stock_current = Column(Float)
    minimum_stock = Column(Float)
    last_update = Column(DateTime, default=func.now(), onupdate=func.now())

class Sales(Base):
    __tablename__ = "sales"
    id = Column(Integer, primary_key=True, index=True)
    transaction_date = Column(DateTime)
    menu_name = Column(String(255), index=True)
    quantity_sold = Column(Float)

class RecipeMapping(Base):
    __tablename__ = "recipe_mapping"
    id = Column(Integer, primary_key=True, index=True)
    menu_name = Column(String(255), index=True)
    ingredient_name = Column(String(255), index=True)
    quantity_used = Column(Float)

class PredictionHistory(Base):
    __tablename__ = "prediction_history"
    id = Column(Integer, primary_key=True, index=True)
    ingredient_name = Column(String(255), index=True)
    days_until_empty = Column(Float)
    status = Column(String(50))
    prediction_date = Column(DateTime, default=func.now())
