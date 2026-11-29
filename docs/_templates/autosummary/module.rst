{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}
{%- if not modules %}
   :members:
{%- endif %}

{% if modules %}
.. autosummary::
   :toctree:
   :recursive:
   :template: autosummary/module.rst
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% endif %}
