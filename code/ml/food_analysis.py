from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType
from pyspark.ml.feature import Tokenizer, HashingTF, IDF, StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
import sys

def create_spark_session(master_url="local[*]"):
    """Create a Spark session for Food Engagement ML"""
    spark = (
        SparkSession.builder
        .appName("Food Engagement ML")
        .master(master_url)
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.executor.cores", "2")
        .getOrCreate()
    )
    hadoop_conf = spark._jsc.hadoopConfiguration()
    hadoop_conf.set("fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    hadoop_conf.set("fs.s3a.aws.credentials.provider",
                    "com.amazonaws.auth.InstanceProfileCredentialsProvider")
    hadoop_conf.set("fs.s3a.endpoint", "s3.amazonaws.com")
    return spark

def read_parquet(spark, folder_path):
    """Read in a Parquet file into a Spark DataFrame."""
    df = spark.read.parquet(folder_path)
    return df

def combine_comments_and_submissions(spark, comments_path, submissions_path):
    """
    Read and combine both comments and submissions data.

    Comments have 'body' field for text content.
    Submissions have 'selftext' field for text content.

    We'll create a unified 'text' column and 'content_type' column.

    Returns:
        Spark DataFrame with combined data containing: subreddit, author, text, content_type
    """
    print("Reading comments and submissions data...")

    # Read both datasets
    comments_df = read_parquet(spark, comments_path)
    submissions_df = read_parquet(spark, submissions_path)

    # Process comments: select needed columns and rename 'body' to 'text'
    comments_subset = (
        comments_df
        .select(
            F.col("subreddit"),
            F.col("author"),
            F.col("body").alias("text"),
            F.col("id"),
            F.col("created_utc"),
            F.col("score")
        )
        .withColumn("content_type", F.lit("comment"))
    )

    # Process submissions: select needed columns and rename 'selftext' to 'text'
    submissions_subset = (
        submissions_df
        .select(
            F.col("subreddit"),
            F.col("author"),
            F.col("selftext").alias("text"),
            F.col("id"),
            F.col("created_utc"),
            F.col("score")
        )
        .withColumn("content_type", F.lit("submission"))
    )

    # Union them together
    print("Combining comments and submissions...")
    combined_df = comments_subset.union(submissions_subset)

    # Filter out deleted/removed authors and empty/null text
    combined_df = combined_df.filter(
        (F.col("author").isNotNull()) &
        (F.col("author") != "[deleted]") &
        (F.col("author") != "[removed]") &
        (F.col("text").isNotNull()) &
        (F.length(F.trim(F.col("text"))) > 0)
    )

    return combined_df

def filter_by_city(df, subreddit_col="subreddit"):
    """Filter and tag posts by city based on subreddit"""
    CITY_SUBREDDITS = {
        "houston": {
            "houstons", "HoustonSocials", "HoustonFood", "HoustonPlatonicR4R", "HoustonClassifieds", 
            "Houstonianr4r", "HoustonEvents", "HoustonTexas", "Houstonphotography", "houstoncirclejerk", 
            "HoustonHistory", "AskHouston", "HoustonBeer", "houstonjobs", "HoustonGardening", "HoustonGuns", 
            "houstongeeks", "HoustonOutlaws", "PokemonGoHouston", "HoustonF1"
        },
        "new york": {
            "nyc", "asknyc", "NYKnicks", "NYYankees", "NYGiants", "newyorkcity", "FoodNYC", "NYStateOfMind", 
            "nyjets", "nycrail", "NewYorkMets", "nycHistory", "newyork", "nyu", "circlejerknyc", 
            "NewYorkIslanders", "columbia", "mets", "RunNYC", "MicromobilityNYC"
        },
        "philly": {
            "philly", "philadelphia", "philadelphiaforall", "PhillyPA", "PhillyPics", "Phillylist", 
            "philadelphiajobs", "phillymeetsup", "SouthPhiladelphia", "phillycirclejerk", "PhiladelphiaHistory", 
            "AskPhilly", "Phillies", "philadelphiamusic", "PhillyStreetArt", "PhiladelphiaFlyers", 
            "philadelphiaeagles", "PhiladelphiaEats", "PhillyUnion", "phillyrunning", "Flyers", "Phillyriders", 
            "Phillywiki2x"
        },
        "los angeles": {
            "AskLosAngeles", "LosAngeles", "lakers", "Dodgers", "LAClippers", "LosAngelesRams", "losangeleskings", 
            "LAFC", "LAGalaxy", "LAlist", "socialhiking", "angelsbaseball", "UCLA", "USC", "FoodLosAngeles",
            "LosAngelesRealEstate", "LARentals", "MovingToLosAngeles", "LosAngelesSocialClub", "CarIndependentLA"
        },
        "chicago": {
            "chicago", "CHICubs", "chicagobulls", "hawks", "chicagofood", "whitesox", "ChicagoSuburbs", 
            "chicagobeer", "chicagotrees", "chicagofire", "AskChicago", "chicagomusicscene", "chicagojobs", 
            "chicagohousing", "ChicagoConcerts", "ChicagoList", "chicagoapartments", "ChicagoFishing",
            "CarFreeChicago", "WindyCity"
        }
    }

    subreddit_to_city = {
        subreddit: city_name
        for city_name, subs in CITY_SUBREDDITS.items()
        for subreddit in subs
    }
    
    def dict_to_spark_map(d: dict):
        pairs = []
        for k, v in d.items():
            pairs.extend([F.lit(k), F.lit(v)])
        return F.create_map(*pairs)

    mapping_expr = dict_to_spark_map(subreddit_to_city)
    df = df.withColumn(
        "city",
        F.coalesce(mapping_expr.getItem(F.col(subreddit_col)), F.lit("other"))
    )
    df_filtered = df.filter(F.col("city") != "other")
    return df_filtered

# Note: I generated 
def get_food_keywords():
    """Comprehensive list of food-related keywords"""
    return [
        # General food terms
        'restaurant', 'restaurants', 'food', 'eat', 'eating', 'ate', 'meal', 'meals',
        'lunch', 'dinner', 'breakfast', 'brunch', 'supper', 'snack', 'bite',
        'cafe', 'cafes', 'coffee', 'coffeeshop', 'bar', 'bars', 'pub', 'pubs',
        'kitchen', 'chef', 'cook', 'cooking', 'cooked', 'recipe', 'recipes',
        'dish', 'dishes', 'menu', 'cuisine', 'culinary',
        
        # Actions and requests
        'recommend', 'recommendation', 'recommendations', 'suggest', 'suggestion',
        'try', 'tried', 'trying', 'taste', 'tasted', 'tasting',
        'delicious', 'tasty', 'yummy', 'amazing', 'incredible', 'fantastic',
        'best', 'favorite', 'favourite', 'good', 'great', 'excellent',
        'spot', 'spots', 'place', 'places', 'joint', 'joints',
        
        # Food discovery phrases
        'where can i', 'where to', 'looking for', 'any good', 'anyone know',
        'place to eat', 'eat at', 'grab a bite', 'get food',
        'food spot', 'dining', 'dine', 'takeout', 'take out', 'delivery',
        'order', 'ordered', 'ordering',
        
        # Quality descriptors
        'authentic', 'fresh', 'homemade', 'local', 'organic',
        'cheap', 'affordable', 'expensive', 'pricey', 'worth it',
        'hidden gem', 'underrated', 'overrated', 'hyped',
        
        # Specific occasions
        'date night', 'anniversary', 'birthday', 'celebration',
        'happy hour', 'late night', 'midnight snack',
        
        # Food service
        'server', 'service', 'waiter', 'waitress', 'host',
        'reservation', 'wait time', 'line', 'queue',
        'takeaway', 'to go', 'togo', 'pickup', 'pick up',
        
        # Food types (general)
        'appetizer', 'entree', 'main course', 'side', 'dessert',
        'drink', 'beverage', 'cocktail', 'beer', 'wine',
        
        # Eating establishments
        'eatery', 'bistro', 'tavern', 'gastropub', 'deli', 'delicatessen',
        'buffet', 'steakhouse', 'grill', 'grille', 'smokehouse',
        'food truck', 'food cart', 'street food', 'food hall', 'market'
    ]

def get_cuisine_keywords():
    """Comprehensive cuisine keyword dictionaries"""
    return {
        'italian': [
            'pizza', 'pizzas', 'pie', 'pies', 'pizzeria', 'pasta', 'pastas', 'italian',
            'mozzarella', 'parmesan', 'parmigiano', 'ricotta', 'provolone',
            'lasagna', 'lasagne', 'spaghetti', 'linguine', 'fettuccine', 'penne',
            'ravioli', 'gnocchi', 'risotto', 'osso buco', 'carbonara', 'alfredo',
            'marinara', 'bolognese', 'pesto', 'bruschetta', 'caprese',
            'gelato', 'tiramisu', 'cannoli', 'panna cotta', 'affogato',
            'calzone', 'stromboli', 'focaccia', 'panini', 'ciabatta',
            'antipasto', 'prosciutto', 'salami', 'mortadella'
        ],
        
        'mexican': [
            'mexican', 'taco', 'tacos', 'burrito', 'burritos', 'quesadilla', 'quesadillas',
            'enchilada', 'enchiladas', 'fajita', 'fajitas', 'tamale', 'tamales',
            'nacho', 'nachos', 'tortilla', 'tortillas', 'taqueria', 'taco truck',
            'salsa', 'guacamole', 'guac', 'pico de gallo', 'mole', 'queso',
            'carnitas', 'al pastor', 'carne asada', 'barbacoa', 'chorizo',
            'pozole', 'menudo', 'elote', 'esquites', 'tlayuda',
            'chimichanga', 'tostada', 'tostadas', 'sope', 'huarache',
            'chilaquiles', 'flautas', 'gordita', 'mulita',
            'ceviche', 'aguachile', 'michelada', 'margarita', 'horchata',
            'tex mex', 'texmex', 'tex-mex'
        ],
        
        'asian': [
            'asian', 'chinese', 'sushi', 'ramen', 'noodle', 'noodles', 'thai', 'vietnamese',
            'pho', 'pad thai', 'pad see ew', 'drunken noodles',
            'dim sum', 'dumpling', 'dumplings', 'bao', 'baozi', 'char siu',
            'wok', 'stir fry', 'fried rice', 'lo mein', 'chow mein',
            'spring roll', 'egg roll', 'potsticker', 'gyoza', 'wonton',
            'general tso', 'orange chicken', 'kung pao', 'mapo tofu',
            'hot pot', 'hotpot', 'shabu shabu', 'sukiyaki',
            'teriyaki', 'hibachi', 'teppanyaki', 'yakitori',
            'bibimbap', 'bulgogi', 'kimchi', 'kbbq', 'korean bbq',
            'banh mi', 'bun', 'vermicelli', 'spring roll',
            'miso', 'udon', 'soba', 'tonkotsu', 'shoyu',
            'tempura', 'katsu', 'donburi', 'bento', 'onigiri',
            'edamame', 'takoyaki', 'okonomiyaki',
            'laksa', 'satay', 'rendang', 'nasi goreng'
        ],
        
        'indian': [
            'indian', 'curry', 'curries', 'tikka', 'tikka masala', 'butter chicken',
            'masala', 'tandoori', 'tandoor', 'naan', 'roti', 'paratha', 'chapati',
            'biryani', 'pilaf', 'pulao', 'samosa', 'samosas', 'pakora', 'pakoras',
            'paneer', 'dal', 'daal', 'dhal', 'lentil', 'chana', 'chickpea',
            'vindaloo', 'korma', 'saag', 'palak', 'aloo gobi',
            'chutney', 'raita', 'lassi', 'mango lassi', 'chai',
            'dosa', 'idli', 'vada', 'uttapam', 'chaat',
            'gulab jamun', 'kheer', 'rasmalai', 'kulfi',
            'rogan josh', 'jalfrezi', 'balti', 'madras'
        ],
        
        'american': [
            'burger', 'burgers', 'hamburger', 'cheeseburger', 'fries', 'french fries',
            'bbq', 'barbeque', 'barbecue', 'ribs', 'pulled pork', 'brisket', 'smoked',
            'steak', 'steaks', 'ribeye', 'sirloin', 'filet', 'filet mignon', 't-bone',
            'wings', 'chicken wings', 'buffalo wings', 'hot wings',
            'hot dog', 'hotdog', 'hot dogs', 'corn dog', 'chili dog',
            'sandwich', 'sandwiches', 'sub', 'subs', 'hoagie', 'grinder',
            'diner', 'grill', 'american', 'comfort food',
            'mac and cheese', 'macaroni', 'mashed potato', 'coleslaw',
            'fried chicken', 'southern', 'soul food', 'po boy', 'poboy',
            'philly cheesesteak', 'cheesesteak', 'reuben', 'club sandwich',
            'meatloaf', 'pot roast', 'chili', 'nachos',
            'milkshake', 'shake', 'float', 'soda', 'cola'
        ],
        
        'breakfast': [
            'breakfast', 'brunch', 'pancake', 'pancakes', 'waffle', 'waffles',
            'eggs', 'egg', 'omelette', 'omelet', 'scrambled', 'fried egg',
            'bacon', 'sausage', 'ham', 'pork roll', 'taylor ham',
            'french toast', 'toast', 'bagel', 'bagels', 'cream cheese', 'lox',
            'donut', 'donuts', 'doughnut', 'doughnuts', 'pastry', 'pastries',
            'croissant', 'croissants', 'muffin', 'muffins', 'scone', 'scones',
            'cereal', 'oatmeal', 'porridge', 'granola', 'yogurt', 'parfait',
            'breakfast burrito', 'breakfast sandwich', 'egg sandwich',
            'hash brown', 'hash browns', 'home fries', 'grits',
            'biscuit', 'biscuits', 'gravy', 'biscuits and gravy',
            'crepe', 'crepes', 'dutch baby', 'quiche',
            'avocado toast', 'smoked salmon', 'eggs benedict',
            'frittata', 'shakshuka', 'huevos rancheros'
        ],
        
        'seafood': [
            'seafood', 'fish', 'fishes', 'shrimp', 'prawns', 'crab', 'crabs',
            'lobster', 'lobsters', 'oyster', 'oysters', 'clam', 'clams', 'mussel', 'mussels',
            'salmon', 'tuna', 'halibut', 'cod', 'bass', 'snapper', 'mahi mahi',
            'tilapia', 'catfish', 'trout', 'swordfish', 'grouper',
            'calamari', 'squid', 'octopus', 'scallop', 'scallops',
            'fish and chips', 'fish fry', 'fried fish', 'grilled fish',
            'fish taco', 'fish tacos', 'crab cake', 'crab cakes',
            'clam chowder', 'lobster roll', 'lobster rolls', 'shrimp cocktail',
            'ceviche', 'poke', 'poke bowl', 'sashimi', 'nigiri',
            'crawfish', 'crayfish', 'boil', 'low country boil'
        ],
        
        'bakery': [
            'bakery', 'bakeries', 'bread', 'breads', 'sourdough', 'baguette',
            'pastry', 'pastries', 'cake', 'cakes', 'cupcake', 'cupcakes',
            'cookie', 'cookies', 'brownie', 'brownies', 'bar', 'bars',
            'pie', 'pies', 'tart', 'tarts', 'cheesecake',
            'croissant', 'croissants', 'danish', 'strudel',
            'cinnamon roll', 'cinnamon bun', 'sticky bun',
            'baked goods', 'dessert', 'desserts', 'sweet', 'sweets',
            'chocolate', 'vanilla', 'caramel', 'frosting', 'icing',
            'layer cake', 'sheet cake', 'wedding cake', 'birthday cake',
            'eclair', 'macaron', 'macaroon', 'cannoli',
            'baklava', 'shortbread', 'biscotti'
        ],
        
        'mediterranean': [
            'mediterranean', 'greek', 'falafel', 'hummus', 'pita', 'gyro', 'gyros',
            'shawarma', 'kebab', 'kebabs', 'kabob', 'kabobs', 'shish kebab',
            'souvlaki', 'moussaka', 'spanakopita', 'tzatziki',
            'dolma', 'baba ganoush', 'tabbouleh', 'fattoush',
            'lebanese', 'turkish', 'middle eastern', 'persian',
            'couscous', 'tagine', 'merguez', 'harissa',
            'halal', 'halal cart', 'halal food',
            'olive oil', 'olives', 'feta', 'feta cheese'
        ],
        
        'french': [
            'french', 'bistro', 'brasserie', 'crepe', 'crepes', 'creperie',
            'croissant', 'baguette', 'brioche', 'pain au chocolat',
            'quiche', 'ratatouille', 'cassoulet', 'bouillabaisse',
            'coq au vin', 'beef bourguignon', 'confit', 'foie gras',
            'escargot', 'steak frites', 'croque monsieur', 'croque madame',
            'nicoise', 'provencal', 'bearnaise', 'hollandaise',
            'macaron', 'eclair', 'tarte tatin', 'creme brulee',
            'mousse', 'souffle', 'mille feuille', 'profiterole'
        ],
        
        'latin': [
            'latin', 'cuban', 'puerto rican', 'colombian', 'venezuelan',
            'peruvian', 'brazilian', 'argentinian', 'caribbean',
            'empanada', 'empanadas', 'arepa', 'arepas', 'plantain', 'plantains',
            'ropa vieja', 'picadillo', 'mofongo', 'tostones',
            'churrasco', 'churrascaria', 'carne asada', 'lomo saltado',
            'pupusa', 'pupusas', 'yuca', 'cassava', 'manioc',
            'croqueta', 'croquetas', 'media noche', 'cubano',
            'chimichurri', 'sofrito', 'adobo', 'sazón',
            'feijoada', 'pão de queijo', 'brigadeiro', 'caipirinha',
            'ceviche', 'anticucho', 'causa', 'pisco sour'
        ],
        
        'other_world': [
            'ethiopian', 'injera', 'doro wat', 'kitfo',
            'german', 'schnitzel', 'bratwurst', 'pretzel', 'sauerbraten',
            'polish', 'pierogi', 'kielbasa', 'bigos',
            'russian', 'borscht', 'pelmeni', 'blini',
            'jamaican', 'jerk', 'jerk chicken', 'oxtail', 'ackee',
            'soul food', 'collard greens', 'black eyed peas', 'cornbread',
            'halal', 'kosher', 'vegan', 'vegetarian', 'gluten free'
        ]
    }

def get_city_specialties():
    """City-specific food specialties"""
    return {
        'philly': [
            'cheesesteak', 'cheese steak', 'hoagie', 'hoagies', 'soft pretzel', 'pretzels',
            'roast pork', 'roast pork sandwich', 'italian market',
            'tastykake', 'tastykakes', 'water ice', 'wooder ice', 'scrapple',
            "pat's", "geno's", "jim's", 'john\'s roast pork', 'dinic\'s',
            'federal donuts', 'reading terminal', 'tomato pie',
            'wawa', 'hoagie fest', 'sarcone', 'amoroso', 'seeded roll',
            'tacconelli', 'lorenzo and sons', 'slice'
        ],
        
        'chicago': [
            'deep dish', 'deep dish pizza', 'chicago style', 'tavern style',
            'italian beef', 'beef sandwich', 'giardiniera', 'hot dog', 'chicago dog',
            'vienna beef', 'sport peppers', 'celery salt', 'neon relish',
            'garrett', 'garrett popcorn', 'chicago mix', 'caramel corn',
            'portillo', "portillo's", 'al\'s beef', 'mr beef',
            'lou malnati', "giordano's", 'pequod', 'uno', 'gino\'s east',
            'jibarito', 'mild sauce', 'italian ice', 'rainbow cone',
            'superdawg', 'gene and jude', 'malort'
        ],
        
        'houston': [
            'tex mex', 'texmex', 'tex-mex', 'kolache', 'kolaches', 'klobasnek',
            'gulf seafood', 'gulf shrimp', 'crawfish', 'crawfish boil', 'mudbugs',
            'bbq', 'texas bbq', 'brisket', 'beef ribs', 'smoked meat',
            'breakfast taco', 'breakfast tacos', 'viet cajun', 'vietnamese cajun',
            'fajita', 'fajitas', 'queso', 'salsa verde', 'taco truck',
            'whataburger', 'shipley', 'shipley donuts', 'kolache factory',
            'pho', 'banh mi', 'crawfish boil', 'boudin',
            'torchy', "torchy's", 'velvet taco', 'tacodeli',
            'killen', 'goode company', 'the pit room', 'truth bbq'
        ],
        
        'new york': [
            'bagel', 'bagels', 'lox', 'schmear', 'cream cheese',
            'deli', 'delicatessen', 'pastrami', 'corned beef', 'reuben',
            'pizza', 'pizza slice', 'dollar slice', 'by the slice', 'new york pizza',
            'bodega', 'bodega sandwich', 'bacon egg and cheese', 'bec',
            'halal cart', 'halal guys', 'street meat', 'chicken over rice',
            'dirty water dog', 'hot dog cart', 'pretzel cart',
            'egg cream', 'black and white cookie', 'rainbow cookie',
            'knish', 'bialy', 'rugelach', 'babka',
            'katz', "katz's", 'russ and daughters', 'zabar', "zabar's",
            'levain', 'joe\'s pizza', "joe's", 'prince street', 'di fara',
            'shake shack', 'gray\'s papaya', 'papaya king', 'nathan\'s',
            'junior\'s', 'peter luger', 'john\'s', 'lombardi',
            'chopped cheese', 'ochopped cheese sandwich'
        ],
        
        'los angeles': [
            'taco', 'tacos', 'taco truck', 'street taco', 'al pastor',
            'korean bbq', 'kbbq', 'ktown', 'koreatown',
            'in-n-out', 'in n out', 'animal style', 'double double',
            'california burrito', 'carne asada fries', 'california style',
            'avocado toast', 'acai bowl', 'smoothie bowl', 'juice bar',
            'food truck', 'food trucks', 'fusion', 'asian fusion',
            'poke', 'poke bowl', 'sushi burrito', 'ramen burger',
            'pink\'s', 'tommy\'s', 'canter\'s', 'langer\'s', 'philippe\'s',
            'grand central market', 'farmers market', 'the grove',
            'kogi', 'guerrilla tacos', 'guisados', 'leo\'s tacos',
            'roscoe\'s', 'roscoe\'s chicken', 'california pizza kitchen',
            'vegan', 'plant based', 'juice cleanse', 'gluten free',
            'newport', 'newport seafood', 'seafood boil', 'cajun crawfish'
        ]
    }

def filter_food_posts(df):
    """Filter posts that are food-related"""
    food_keywords = get_food_keywords()

    # Create regex pattern with word boundaries
    food_pattern = '|'.join([f'\\b{kw}\\b' for kw in food_keywords])

    # Filter based on text containing food keywords
    food_df = df.filter(
        F.lower(F.col('text')).rlike(food_pattern)
    )

    # Filter out null text (already done in combine function, but just to be safe)
    food_df = food_df.filter(F.col('text').isNotNull())

    return food_df

def extract_cuisines_udf_func(text, city):
    """Extract all matching cuisines from text"""
    if text is None:
        text = ""

    # Use text for matching
    full_text = text.lower()
    found_cuisines = set()

    cuisine_keywords = get_cuisine_keywords()
    city_specialties = get_city_specialties()

    # Check city specialty first (highest priority)
    if city in city_specialties:
        for keyword in city_specialties[city]:
            if keyword in full_text:
                found_cuisines.add(f'{city}_specialty')
                break

    # Check each cuisine type
    for cuisine, keywords in cuisine_keywords.items():
        for keyword in keywords:
            # Check with word boundaries (spaces, start, or end)
            if f' {keyword} ' in f' {full_text} ' or full_text.startswith(keyword) or full_text.endswith(keyword):
                found_cuisines.add(cuisine)
                break

    # Return list of cuisines or 'other' if none found
    return list(found_cuisines) if found_cuisines else ['other']

def extract_cuisine_features(food_df):
    """Extract cuisine types from food posts"""
    # Register UDF
    from pyspark.sql.types import ArrayType, StringType
    extract_cuisines_udf = F.udf(extract_cuisines_udf_func, ArrayType(StringType()))

    # Apply UDF to extract cuisines
    food_df = food_df.withColumn(
        'cuisines',
        extract_cuisines_udf(F.col('text'), F.col('city'))
    )

    # Explode so each cuisine gets its own row
    food_df = food_df.withColumn('cuisine_type', F.explode(F.col('cuisines')))

    return food_df

def engineer_features(df):
    """Engineer additional features for ML model"""
    # Text length (using 'text' column from combined data)
    df = df.withColumn('post_length', F.length(F.col('text')))

    # Hour posted (from created_utc timestamp)
    df = df.withColumn('hour_posted', F.hour(F.from_unixtime(F.col('created_utc'))))

    # Day of week (0 = Monday, 6 = Sunday)
    df = df.withColumn('day_of_week', F.dayofweek(F.from_unixtime(F.col('created_utc'))))

    # Is weekend
    df = df.withColumn('is_weekend', (F.col('day_of_week').isin([1, 7])).cast('int'))

    # Number of comments as additional feature (only available for submissions)
    if 'num_comments' in df.columns:
        df = df.withColumn('num_comments', F.coalesce(F.col('num_comments'), F.lit(0)).cast('double'))
    else:
        df = df.withColumn('num_comments', F.lit(0).cast('double'))

    # Upvote ratio (if available, typically for submissions)
    if 'upvote_ratio' in df.columns:
        df = df.withColumn('upvote_ratio', F.coalesce(F.col('upvote_ratio'), F.lit(0.5)).cast('double'))
    else:
        df = df.withColumn('upvote_ratio', F.lit(0.5).cast('double'))

    # Has question mark (asking for recommendations)
    df = df.withColumn('has_question', F.col('text').contains('?').cast('int'))

    # Use text as full_text for consistency with the pipeline
    df = df.withColumn('full_text', F.col('text'))

    return df

def build_ml_pipeline(df):
    """Build the ML pipeline for engagement prediction"""
    # Tokenize text
    tokenizer = Tokenizer(inputCol="full_text", outputCol="words")
    
    # TF-IDF
    hashingTF = HashingTF(inputCol="words", outputCol="raw_features", numFeatures=1000)
    idf = IDF(inputCol="raw_features", outputCol="tfidf_features")
    
    # Index categorical features
    city_indexer = StringIndexer(inputCol="city", outputCol="city_idx", handleInvalid="keep")
    cuisine_indexer = StringIndexer(inputCol="cuisine_type", outputCol="cuisine_idx", handleInvalid="keep")
    
    # Assemble all features
    assembler = VectorAssembler(
        inputCols=[
            "tfidf_features",
            "city_idx", 
            "cuisine_idx",
            "post_length",
            "hour_posted",
            "day_of_week",
            "is_weekend",
            "has_question"
        ],
        outputCol="features",
        handleInvalid="skip"
    )
    
    # Random Forest Regressor
    rf = RandomForestRegressor(
        labelCol="score",
        featuresCol="features",
        numTrees=100,
        maxDepth=10,
        seed=42
    )
    
    # Build pipeline
    pipeline = Pipeline(stages=[
        tokenizer,
        hashingTF,
        idf,
        city_indexer,
        cuisine_indexer,
        assembler,
        rf
    ])
    
    return pipeline

def train_evaluate_model(df, pipeline):
    """Train and evaluate the model"""
    # Split data
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    
    print(f"Training set size: {train_df.count()}")
    print(f"Test set size: {test_df.count()}")
    
    # Train model
    print("\nTraining model...")
    model = pipeline.fit(train_df)
    
    # Make predictions
    print("Making predictions...")
    predictions = model.transform(test_df)

    # CACHE: We'll use predictions for evaluation AND CSV export
    predictions = predictions.cache()
    predictions.count()  # Force materialization

    # Evaluate
    evaluator_rmse = RegressionEvaluator(
        labelCol="score",
        predictionCol="prediction",
        metricName="rmse"
    )
    
    evaluator_r2 = RegressionEvaluator(
        labelCol="score",
        predictionCol="prediction",
        metricName="r2"
    )
    
    evaluator_mae = RegressionEvaluator(
        labelCol="score",
        predictionCol="prediction",
        metricName="mae"
    )
    
    rmse = evaluator_rmse.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)
    mae = evaluator_mae.evaluate(predictions)

    print(f"\nModel Performance:")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.4f}")

    # Store metrics for later saving
    metrics = {
        'rmse': rmse,
        'r2': r2,
        'mae': mae,
        'train_size': train_df.count(),
        'test_size': test_df.count()
    }

    return model, predictions, metrics

def analyze_feature_importance(model, cuisine_df):
    """Analyze feature importance and cuisine patterns by city"""
    # Get feature importances from Random Forest
    rf_model = model.stages[-1]
    feature_importances = rf_model.featureImportances.toArray()

    # Define feature names based on the assembler configuration
    feature_names = [
        "tfidf_features",
        "city_idx",
        "cuisine_idx",
        "post_length",
        "hour_posted",
        "day_of_week",
        "is_weekend",
        "has_question"
    ]

    # Create a list of feature importance tuples
    importance_list = []
    for idx, importance in enumerate(feature_importances):
        if idx < len(feature_names):
            importance_list.append({
                'feature_index': idx,
                'feature_name': feature_names[idx] if idx < len(feature_names) else f'feature_{idx}',
                'importance': float(importance)
            })
        else:
            importance_list.append({
                'feature_index': idx,
                'feature_name': f'tfidf_{idx - len(feature_names)}',
                'importance': float(importance)
            })

    # Sort by importance
    importance_list = sorted(importance_list, key=lambda x: x['importance'], reverse=True)

    print("\nTop 10 Most Important Features:")
    for i, feat in enumerate(importance_list[:10]):
        print(f"{i+1}. {feat['feature_name']}: {feat['importance']:.4f}")

    # Analyze engagement by cuisine and city
    print("\nComputing cuisine statistics by city and cuisine...")

    cuisine_city_stats = cuisine_df.groupBy('city', 'cuisine_type').agg(
        F.avg('score').alias('avg_score'),
        F.count('*').alias('post_count'),
        F.stddev('score').alias('std_score')
    ).orderBy('city', F.desc('avg_score'))

    # CACHE: We'll reuse this for CSV export
    cuisine_city_stats = cuisine_city_stats.cache()
    cuisine_city_stats.count()  # Force materialization

    # Overall cuisine statistics
    print("Computing overall cuisine statistics...")

    overall_cuisine_stats = cuisine_df.groupBy('cuisine_type').agg(
        F.avg('score').alias('avg_score'),
        F.count('*').alias('total_posts'),
        F.stddev('score').alias('std_score')
    ).orderBy(F.desc('avg_score'))

    # CACHE: We'll reuse this for CSV export
    overall_cuisine_stats = overall_cuisine_stats.cache()
    overall_cuisine_stats.count()  # Force materialization

    return cuisine_city_stats, overall_cuisine_stats, importance_list

def main():
    """Main function for Food Engagement ML Analysis"""
    # Parse command line arguments
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"

    # Create Spark session
    print("Creating Spark session...")
    spark = create_spark_session(master_url)
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")

    # Read and combine comments and submissions data
    print("\nReading data from S3...")
    comments_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/comments/"
    submissions_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"

    combined_df = combine_comments_and_submissions(spark, comments_file, submissions_file)

    # Filter by city
    print("\nFiltering items by city...")
    city_df = filter_by_city(combined_df, subreddit_col="subreddit")
    
    # Filter for food-related posts
    print("\nFiltering for food-related posts...")
    food_df = filter_food_posts(city_df)
    
    # Extract cuisines
    print("\nExtracting cuisine types...")
    cuisine_df = extract_cuisine_features(food_df)

    # Engineer features
    print("\nEngineering features...")
    feature_df = engineer_features(cuisine_df)
    
    # Filter out 'other' cuisine for focused analysis (optional)
    print("\nFiltering for specific cuisine types...")
    feature_df = feature_df.filter(F.col('cuisine_type') != 'other')
    
    # Select relevant columns and filter out extreme outliers in score
    feature_df = feature_df.filter(
        (F.col('score') <= 10000)
    )

    # CACHE: Feature engineering is expensive, cache before train/test split
    print("Caching feature DataFrame...")
    feature_df = feature_df.cache()
    final_count = feature_df.count()  # Force materialization
    print(f"Posts after filtering outliers: {final_count:,}")

    # Build ML pipeline
    print("\nBuilding ML pipeline...")
    pipeline = build_ml_pipeline(feature_df)
    
    # Train and evaluate
    print("\nTraining and evaluating model...")
    model, predictions, metrics = train_evaluate_model(feature_df, pipeline)

    # Analyze feature importance and cuisine patterns
    print("\nAnalyzing feature importance and cuisine patterns...")
    cuisine_stats, overall_stats, feature_importances = analyze_feature_importance(model, feature_df)

    # Save results to CSV
    print("\nSaving results to CSV files...")
    import os
    import pandas as pd
    os.makedirs("output", exist_ok=True)

    # Save model performance metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv("output/model_performance.csv", index=False)
    print("Saved: output/model_performance.csv")

    # Save feature importances
    importance_df = pd.DataFrame(feature_importances)
    importance_df.to_csv("output/feature_importance.csv", index=False)
    print("Saved: output/feature_importance.csv")

    # Convert to Pandas and save cuisine stats by city
    cuisine_stats_pandas = cuisine_stats.toPandas()
    cuisine_stats_pandas.to_csv("output/cuisine_city_stats.csv", index=False)
    print("Saved: output/cuisine_city_stats.csv")

    # Save overall cuisine statistics
    overall_stats_pandas = overall_stats.toPandas()
    overall_stats_pandas.to_csv("output/overall_cuisine_stats.csv", index=False)
    print("Saved: output/overall_cuisine_stats.csv")

    # Save sample predictions with details
    predictions_sample = predictions.select(
        'city',
        'cuisine_type',
        'score',
        'prediction',
        'content_type',
        'post_length',
        'hour_posted',
        'day_of_week',
        'is_weekend',
        'has_question'
    ).limit(10000).toPandas()
    predictions_sample.to_csv("output/predictions_sample.csv", index=False)
    print("Saved: output/predictions_sample.csv (sample of 10,000 predictions)")

    # Create a summary statistics file
    summary_stats = feature_df.groupBy('city', 'cuisine_type').agg(
        F.count('*').alias('total_items'),
        F.avg('score').alias('avg_score'),
        F.stddev('score').alias('std_score'),
        F.min('score').alias('min_score'),
        F.max('score').alias('max_score'),
        F.avg('post_length').alias('avg_post_length'),
        F.sum(F.when(F.col('content_type') == 'comment', 1).otherwise(0)).alias('num_comments'),
        F.sum(F.when(F.col('content_type') == 'submission', 1).otherwise(0)).alias('num_submissions')
    ).orderBy('city', F.desc('avg_score'))

    summary_stats_pandas = summary_stats.toPandas()
    summary_stats_pandas.to_csv("output/food_engagement_summary.csv", index=False)
    print("Saved: output/food_engagement_summary.csv")

    print("CSV files saved successfully!")

    spark.stop()

if __name__ == "__main__":
    main()