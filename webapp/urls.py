"""Root URL configuration for the Chip Demand & Risk Analytics GUI."""

from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("dashboard.urls")),
    re_path(
        r"^figures/(?P<path>.*)$",
        serve,
        {"document_root": str(settings.FIGURES_ROOT)},
    ),
]
