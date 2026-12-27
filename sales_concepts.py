"""Potential headline concepts. A tag alone is never a revenue mapping.

Eligibility additionally requires a consolidated title, a complete arithmetic
proof from the statement itself and independent, exact-period USD facts.
"""
TOTAL_COSTS = frozenset(("CostsAndExpenses", "OperatingCostsAndExpenses", "OperatingExpenses"))
COST = frozenset((
    "CostOfRevenue", "CostOfGoodsSold", "CostOfServices", "CostOfGoodsAndServicesSold",
    "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
    "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization",
))

# These raw series are always independently downloadable. An off-face
# fact may be superseded in the headline only while the raw series survives.
SEPARATE_SERIES = {
    "Revenues": "revenues_total",
    "SalesRevenueNet": "net_sales",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "contract_revenue",
    "RevenueFromContractWithCustomerIncludingAssessedTax": "contract_revenue_incl_tax",
}

SALES = {
    "SalesRevenueGoodsNet": "Ventas netas de bienes",
    "SalesRevenueServicesNet": "Ventas netas de servicios",
    "RealEstateRevenueNet": "Ingresos inmobiliarios netos",
    "OperatingLeasesIncomeStatementLeaseRevenue": "Ingresos por arrendamientos operativos",
    "OperatingLeaseLeaseIncome": "Ingresos por arrendamientos operativos",
    "RevenueFromLeasedAndOwnedHotels": "Ingresos de hoteles en propiedad o arrendados",
    "HealthCareOrganizationRevenue": "Ingresos de servicios de salud",
    "HealthCareOrganizationRevenueNetOfPatientServiceRevenueProvisions": "Ingresos de salud netos de provisiones",
    "HealthCareOrganizationPatientServiceRevenue": "Ingresos por servicios a pacientes",
    "HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts": "Servicios a pacientes netos de incobrables",
    "ContractsRevenue": "Ingresos de contratos",
    "RevenueMineralSales": "Ventas de minerales",
    "RoyaltyRevenue": "Ingresos por regalías",
    "AdvertisingRevenue": "Ingresos de publicidad",
    "RevenueOilAndGasServices": "Ingresos por servicios de petróleo y gas",
    "OilAndGasRevenue": "Ingresos de petróleo y gas",
    "OilAndGasSalesRevenue": "Ventas de petróleo y gas",
    "ElectricUtilityRevenue": "Ingresos del servicio eléctrico",
    "UtilityRevenue": "Ingresos de servicios públicos",
    "ElectricDomesticRegulatedRevenue": "Ingresos eléctricos regulados en el país",
    "HomeBuildingRevenue": "Ingresos de construcción de viviendas",
    "FoodAndBeverageRevenue": "Ingresos de alimentos y bebidas",
    "SalesRevenueEnergyServices": "Ventas de servicios energéticos",
    "GasGatheringTransportationMarketingAndProcessingRevenue": "Ingresos de la cadena de gas",
    "RefiningAndMarketingRevenue": "Ingresos de refinación y comercialización",
    "InvestmentAdvisoryManagementAndAdministrativeFees": "Honorarios de asesoría, gestión y administración",
    "AssetManagementFees1": "Comisiones de gestión de activos",
    "AssetManagementFees": "Comisiones de gestión de activos",
    "GoldProductsAndServicesRevenue": "Ingresos de productos y servicios de oro",
    "LicenseAndServicesRevenue": "Ingresos por licencias y servicios",
    "LicensesRevenue": "Ingresos por licencias",
    "CargoAndFreightRevenue": "Ingresos por transporte de carga",
    "TechnologyServicesRevenue": "Ingresos por servicios tecnológicos",
    "LandSales": "Ventas de terrenos",
}
