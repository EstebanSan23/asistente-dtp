"""
dataset_texto.py
================
Corpus del dominio DTP: 5 intenciones (42 frases c/u) + clase de rechazo `desconocida` (60 frases).
Incluye faltas de ortografía, mensajes sin acentos y lenguaje informal. Durante el entrenamiento se
aumenta con copias ruidosas (ver nlp_utils.agregar_ruido_ortografico).

Para adaptarlo a DTPs reales, basta con agregar frases a cada lista y volver a ejecutar
`python entrenar_y_guardar.py`.
"""

datos_texto = {
    "saludo": [
        "hola", "hola buenos dias", "buenas tardes", "buenas noches", "hola que tal", "hey hola",
        "saludos", "buen dia", "hola soy nuevo en la empresa", "hola es mi primer dia de entrenamiento",
        "hola asistente", "buenas", "que onda hola", "hola como estas", "holaa", "ola buenas tardes",
        "hola vengo a mi onboarding", "buenos dias asistente de dtp", "hola acabo de ingresar al equipo",
        "hello", "que tal buenas tardes", "hola amigo", "saludos cordiales", "hola me asignaron este asistente",
        "hola buen dia soy colaborador nuevo", "buenas noches estoy empezando mi capacitacion", "hola bot",
        "hola quien eres", "hola me puedes orientar", "hey buenas", "hola de nuevo", "buen dia equipo",
        "buenas tardes me podrias ayudar con mi dtp", "hola buenas noches", "hola estoy iniciando mi entrenamiento",
        "que gusto saludarte", "hola equipo de soporte", "buen dia me presento soy nuevo", "hola tengo una consulta",
        "buenas tardes asistente", "hola hola", "hola mucho gusto",
    ],
    "consultar_paso": [
        "que hago en el paso 1", "explicame el paso 2 del dtp", "en que consiste el paso 3",
        "cual es el siguiente paso del procedimiento", "como se hace la validacion de la informacion",
        "que se hace en el cierre del proceso", "como funciona la aprobacion", "que sigue despues de la validacion",
        "que debo hacer primero en el procedimiento", "describeme los pasos del dtp", "q hago en el pasoo 2",
        "como valido los datos del cliente", "cuales son los pasos del procedimiento de alta",
        "que hago despues de capturar la informacion", "en que paso voy si ya termine el registro",
        "como cierro el caso al final", "que hay que hacer en el paso uno", "explicame como se aprueba una solicitud",
        "cual es el orden de los pasos", "paso 3 que se hace", "no entiendo el paso 2",
        "como hago la validasion de datos", "que sigue una vez aprobado", "detalle del paso 1 del dtp",
        "me explicas como cerrar el procedimiento", "cuanto tiempo tengo para completar el paso 2",
        "que tengo que verificar en la validacion", "como inicio el procedimiento de facturacion",
        "que acciones corresponden en el cierre", "como se procesa una devolucion paso a paso",
        "dime que sigue en el dtp", "que se hace en el primer paso",
        "que hago al terminar la validacion", "como se llena el paso 2", "que pasos siguen en el procedimiento de alta de cliente",
        "explicame el cierre paso por paso", "como funciona el paso 3 del dtp", "que se necesita para aprobar el caso",
        "cual es el primer paso que debo hacer", "me puedes explicar la validacion", "en el paso 1 que informacion capturo",
        "como termino el proceso al final",
    ],
    "solicitar_herramienta_sistema": [
        "que sistema debo usar", "que sistema uso en este paso", "en que software registro la informacion",
        "donde capturo los datos del cliente", "uso sap o excel", "que formato debo llenar",
        "donde esta el portal de clientes", "con que herramienta hago la validacion",
        "que plataforma se utiliza para el procedimiento", "a que aplicacion debo entrar",
        "necesito acceso a sap para el paso 1", "que plantilla de excel debo usar", "ke formato lleno para el registro",
        "en que portal subo la evidencia", "como entro al portal de clientes", "se usa sap para la facturacion",
        "donde descargo el formulario de alta", "que programa uso para dar seguimiento", "cual es la liga del portal",
        "que herramienta se usa en el cierre", "tengo que usar excel o el formulario",
        "en que sistema se registra la devolucion", "me das el nombre del sistema para validar",
        "con que usuario entro a sap", "en donde se llena el formulario", "que app utilizo para enviar el caso",
        "donde encuentro la plantilla de seguimiento", "necesito la herramienta para aprobar",
        "uso el portal o sap para cerrar", "que sistemas necesito para el entrenamiento",
        "donde registro el ticket", "que software abro primero",
        "que sistema se usa en el paso 2", "donde se captura el folio", "en que herramienta valido los datos",
        "que formato se usa para solicitar aprobacion", "cual es el sistema para la facturacion",
        "tengo que abrir sap para el registro", "que hoja de excel debo llenar", "en cual portal envio el caso",
        "cual es la plataforma para el cierre", "que herramienta uso para cargar la evidencia",
    ],
    "escalar_duda": [
        "tengo un error que no aparece en el manual", "el sistema marca una falla y no se que hacer",
        "necesito hablar con un supervisor", "quiero hablar con una persona", "a quien le escalo este problema",
        "no encuentro la solucion en el dtp", "necesito ayuda de un humano", "me sale un error raro",
        "se cayo el sistema y no puedo continuar", "tengo una duda que el manual no resuelve",
        "marca error en sap y no se que hacer", "con quien reporto una falla", "el portal no me deja enviar el caso",
        "contacto de la mesa de ayuda", "esto no esta en el procedimiento que hago",
        "pasame con mi lider de proceso", "sale una pantalla de error y nadie me explico",
        "quiero levantar un ticket de soporte", "el sap se congelo y perdi mi informacion",
        "a quien le pregunto si no viene en el dtp", "hay un problema que no puedo resolver solo",
        "necesito escalar una incidencia", "me bloquearon el acceso y no se por que", "el formulario no guarda mis datos",
        "error inesperado al validar", "necesito soporte tecnico urgente", "me urge hablar con alguien de ti",
        "ninguna opcion del manual me sirve", "reportar un fallo del sistema", "mi supervisor no responde a quien acudo",
        "aparecio un mensaje que no conozco", "no puedo avanzar por un error",
        "me sale un error y no aparece en el manual", "el sistema se trabo y no se que hago",
        "quien me puede ayudar con una falla", "no encuentro en el dtp lo que me paso",
        "tengo un problema tecnico que no esta documentado", "necesito comunicarme con mi supervisor",
        "el error de sap no viene en el procedimiento", "a quien le reporto un error del portal",
        "me aparece un mensaje de falla", "requiero apoyo de soporte para un problema",
    ],
    "despedida": [
        "adios", "hasta luego", "chao", "nos vemos", "muchas gracias por tu ayuda", "gracias eso es todo",
        "me despido gracias", "hasta pronto gracias", "bye", "listo muchas gracias", "gracias por todo",
        "ya no tengo mas dudas gracias", "hasta manana", "que tengas buen dia", "eso es todo por hoy",
        "grasias nos vemos", "perfecto gracias adios", "muy amable hasta luego", "cuidate hasta la proxima",
        "gracias me fue de mucha ayuda", "ok gracias bye", "fue todo muchas gracias", "me retiro gracias",
        "hasta la vista", "gracias por la orientacion", "ya quedo resuelto gracias", "excelente gracias hasta luego",
        "terminamos por hoy gracias", "nos vemos luego", "chau gracias", "listo eso era todo", "gracias por tu tiempo adios",
        "gracias adios", "muchas gracias hasta luego", "gracias por la ayuda nos vemos", "ya es todo gracias",
        "bye bye gracias", "hasta luego que estes bien", "gracias por resolver mis dudas",
        "con eso es suficiente gracias", "nos vemos pronto gracias", "adios y gracias por todo",
    ],
    # Clase de RECHAZO (fallback): mensajes fuera del dominio de DTPs. Permite que el SVM aprenda a decir "no sé"
    # en lugar de forzar siempre una de las 5 intenciones.
    "desconocida": [
        "cual es la ciudad mas grande del mundo", "va a llover manana", "hace frio afuera", "dime un chiste",
        "cuentame algo gracioso", "quien es el presidente de mexico", "recomiendame una serie para ver",
        "cual es la mejor pelicula del año", "como se prepara un pastel de chocolate", "receta de tacos al pastor",
        "quien gano el mundial", "resultado del partido de futbol", "cuanto es 25 por 4", "traduce esta palabra al ingles",
        "cual es el mejor celular", "donde queda la playa mas cercana", "cuanto cuesta un vuelo a madrid",
        "que hora es", "cual es tu cancion favorita", "que significa la vida", "como bajo de peso rapido",
        "dame consejos para ligar", "cuantos habitantes tiene china", "recomiendame un libro de ciencia ficcion",
        "cual es el precio del dolar hoy", "como cuido a mi perro", "quien invento el telefono",
        "que animal es mas rapido", "como se juega ajedrez", "cual es la distancia a la luna", "me aburro cuentame algo",
        "que hago este fin de semana", "dime un dato curioso", "como hacer una fogata", "que musica me recomiendas",
        "como sembrar tomates", "cual es la mejor pizzeria", "como aprendo a tocar guitarra",
        "quien es el mejor jugador de basquetbol", "cuando es el proximo eclipse", "me puedes escribir un poema",
        "que ropa me pongo para una boda", "que dia es hoy", "cuentame una historia", "como llego al aeropuerto",
        "cual es el mejor restaurante cerca", "que deporte me recomiendas", "como hago ejercicio en casa",
        "cuanto mide el everest", "que hay de comer", "quien escribio don quijote", "como se dice hola en frances",
        "dame una idea para un regalo", "como se cambia una llanta", "cual es el signo zodiacal de leo",
        "cuantos años tiene el universo", "que planeta es el mas grande", "como puedo ahorrar dinero",
        "cual es la mejor marca de tenis", "recomiendame un podcast",
    ],
}


def como_dataframe():
    """Devuelve el corpus como DataFrame con columnas [texto, intencion]."""
    import pandas as pd

    return pd.DataFrame(
        [(frase, intencion) for intencion, frases in datos_texto.items() for frase in frases],
        columns=["texto", "intencion"],
    )
